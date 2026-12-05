"""Edge-case / robustness matrix for the scoring API.

Each case sends a deliberately awkward payload and records the HTTP status,
which model answered, and the warnings attached. The same cases are asserted
in tests/test_api.py, and the table is reproduced in the report (section 5.2).

Run:  python -m src.serving.robustness
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]


def base_payload() -> dict:
    t = pd.read_parquet(ROOT / "data/splits/test.parquet")
    r = t[t["Class"] == 1].iloc[0]
    return {"transaction_id": "edge-1", "Time": float(r["Time"]), "Amount": float(r["Amount"]),
            **{f"V{i}": float(r[f"V{i}"]) for i in range(1, 29)}}


def _without(d: dict, *keys) -> dict:
    return {k: v for k, v in d.items() if k not in keys}


def cases(base: dict) -> list[tuple[str, object, int]]:
    """(name, json body or raw string, expected status)."""
    return [
        ("valid_fraud_transaction", base, 200),
        ("missing_one_pca_field (omitted)", _without(base, "V7"), 200),
        ("pca_field_null", {**base, "V14": None}, 200),
        ("all_pca_fields_missing", _without(base, *[f"V{i}" for i in range(1, 29)]), 200),
        ("extreme_outlier_amount_1e8", {**base, "Amount": 1e8}, 200),
        ("extreme_outlier_V14_-1e6", {**base, "V14": -1e6}, 200),
        ("integer_instead_of_float", {**base, "Amount": 10}, 200),
        ("amount_as_string", {**base, "Amount": "12.50"}, 422),
        ("negative_amount", {**base, "Amount": -5.0}, 422),
        ("missing_required_Amount", _without(base, "Amount"), 422),
        ("missing_transaction_id", _without(base, "transaction_id"), 422),
        ("unknown_extra_field", {**base, "merchant_cat": "travel"}, 422),
        ("magnitude_above_1e9", {**base, "V1": 1e12}, 422),
        ("NaN_literal", json.dumps(base).replace('"V5": ' + json.dumps(base["V5"]), '"V5": NaN'), 422),
        ("Infinity_literal", json.dumps(base).replace('"V6": ' + json.dumps(base["V6"]), '"V6": Infinity'), 422),
        ("malformed_json", '{"transaction_id": "x", "Time": 1,', 422),
        ("empty_body", "", 422),
        ("json_array_not_object", [base], 422),
    ]


def run_case(client: TestClient, name: str, body, path: str = "/predict"):
    if isinstance(body, str):
        r = client.post(path, content=body, headers={"content-type": "application/json"})
    else:
        r = client.post(path, json=body)
    out = {"case": name, "status": r.status_code}
    js = r.json()
    if r.status_code == 200:
        out.update(model_used=js["model_used"], prob=round(js["fraud_probability"], 4),
                   is_fraud=js["is_fraud"], warnings=js["warnings"])
    else:
        out["error"] = (js.get("details") or [{}])[0].get("msg", js.get("error"))
    return out


def main():
    from src.serving.app import app
    base = base_payload()
    rows = []
    with TestClient(app) as c:
        for name, body, expected in cases(base):
            res = run_case(c, name, body)
            res["expected"] = expected
            res["pass"] = res["status"] == expected
            rows.append(res)
        big = {"transactions": [{**base, "transaction_id": f"b{i}"} for i in range(1001)]}
        res = run_case(c, "batch_over_1000_records", big, "/predict/batch")
        rows.append({**res, "expected": 422, "pass": res["status"] == 422})

    # degraded modes
    os.environ["FRAUD_CHAOS_PRIMARY_FAIL"] = "1"
    with TestClient(app) as c:
        res = run_case(c, "primary_model_failure (chaos)", base)
        rows.append({**res, "expected": 200, "pass": res.get("model_used") == "fallback_logreg"})
        from src.serving import app as app_mod
        app_mod.STATE["predictor"].fallback = None
        res = run_case(c, "primary_and_fallback_failure", base)
        rows.append({**res, "expected": 200, "pass": res.get("model_used") == "rule_based"})
    os.environ.pop("FRAUD_CHAOS_PRIMARY_FAIL")

    (ROOT / "reports/robustness.json").write_text(json.dumps(rows, indent=2))
    for r in rows:
        detail = r.get("model_used") or r.get("error")
        print(f"{'PASS' if r['pass'] else 'FAIL'}  {r['status']}  {r['case']:36s} {detail}  {r.get('warnings', '')}")


if __name__ == "__main__":
    main()
