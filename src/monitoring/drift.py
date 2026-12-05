"""Feature & prediction drift monitoring (PSI + two-sample KS).

Reference = training snapshot written by train.py:
  artifacts/reference_profile.json  (decile bin edges + proportions per feature,
                                     and the validation score distribution)
  artifacts/reference_sample.parquet (20k training rows for hour-matched PSI / KS)

Alert policy (per feature, per monitoring window):
  PSI < 0.10              OK
  0.10 <= PSI < 0.25      WARN   (investigate, no action)
  PSI >= 0.25             ALERT  (feature: investigate; model score: retrain candidate)
  KS: D >= 0.10 and p < 0.01 confirms a distribution shift.
  Missing rate > 5% in any feature -> DATA_QUALITY_INCIDENT (fix the pipe;
  never retrain on broken inputs).

Run as a CLI on any window of traffic:
  python -m src.monitoring.drift --current data/splits/test.parquet
Or the demo (natural temporal drift + 3 synthetic scenarios):
  python -m src.monitoring.drift --demo
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.data_pipeline import MODEL_FEATURES, add_features

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "artifacts"
REPORTS = ROOT / "reports"
PSI_WARN, PSI_ALERT = 0.10, 0.25
KS_D, KS_P = 0.10, 0.01
MISSING_ALERT = 0.05          # >5% nulls in any feature = upstream data-quality incident
EPS = 1e-4


def psi(ref_props, edges, values) -> float:
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return float("nan")
    counts, _ = np.histogram(np.clip(values, edges[0], edges[-1]), bins=edges)
    cur = np.clip(counts / counts.sum(), EPS, None)
    ref = np.clip(np.asarray(ref_props), EPS, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def level(p: float) -> str:
    if np.isnan(p):
        return "NO_DATA"
    return "ALERT" if p >= PSI_ALERT else "WARN" if p >= PSI_WARN else "OK"


def drift_report(current: pd.DataFrame, scores: np.ndarray | None = None,
                 hour_matched: bool = True, n_bins: int = 10) -> dict:
    """Compare a window of traffic to the training reference.

    hour_matched=True restricts the reference to training rows from the same
    hours of day as the current window. Several PCA components follow a
    strong daily cycle in this dataset, so comparing an evening window to the
    whole (mostly daytime) training set raises false alarms every evening.
    """
    profile = json.loads((ART / "reference_profile.json").read_text())
    ref_all = pd.read_parquet(ART / "reference_sample.parquet")
    ref = ref_all
    if hour_matched:
        ref = ref_all[ref_all["hour_of_day"].isin(current["hour_of_day"].dropna().unique())]
        if len(ref) < 500:            # too few reference rows -> fall back to global
            ref, hour_matched = ref_all, False
    rows = []
    for f in MODEL_FEATURES:
        r = ref[f].dropna().to_numpy()
        edges = np.unique(np.quantile(r, np.linspace(0, 1, n_bins + 1)))
        rc, _ = np.histogram(r, bins=edges)
        p = psi(rc / rc.sum(), edges, current[f])
        ks = ks_2samp(r, current[f].dropna())
        miss = float(current[f].isna().mean())
        lvl = level(p)
        if f == "hour_of_day" and hour_matched:
            lvl = "OK"                # matched by construction; tracked via traffic mix
        rows.append({
            "feature": f, "psi": round(p, 4), "psi_level": lvl,
            "ks_d": round(float(ks.statistic), 4), "ks_p": float(ks.pvalue),
            "ks_shift": bool(ks.statistic >= KS_D and ks.pvalue < KS_P),
            "missing_rate": round(miss, 4),
            "dq_alert": miss > MISSING_ALERT,
            "mean_ref": round(float(r.mean()), 4), "mean_cur": round(float(current[f].mean()), 4),
        })
    out = {"n_rows": int(len(current)), "reference_rows": int(len(ref)),
           "hour_matched": hour_matched, "features": rows}
    if scores is not None:
        sp = psi(profile["score"]["proportions"], profile["score"]["edges"], scores)
        out["score_psi"] = round(sp, 4)
        out["score_psi_level"] = level(sp)
    levels = [r["psi_level"] for r in rows]
    dq = [r["feature"] for r in rows if r["dq_alert"]]
    out["summary"] = {"ALERT": levels.count("ALERT"), "WARN": levels.count("WARN"),
                      "OK": levels.count("OK"), "data_quality_alerts": dq}
    # Escalation ladder. Feature PSI alone never triggers retraining: in this
    # dataset several PCA inputs shift day-over-day while model quality holds
    # (see report 5.3), so retraining is driven by the *output* distribution
    # and, once chargeback labels mature, by measured PR-AUC / recall decay.
    if dq:
        out["action"] = "DATA_QUALITY_INCIDENT"      # fix the pipe, do NOT retrain on broken data
    elif out.get("score_psi_level") == "ALERT":
        out["action"] = "RETRAIN_CANDIDATE"
    elif out["summary"]["ALERT"] or out.get("score_psi_level") == "WARN":
        out["action"] = "INVESTIGATE"
    else:
        out["action"] = "NONE"
    return out


def _score(df: pd.DataFrame) -> np.ndarray:
    model = joblib.load(ART / "model.joblib")
    return model.predict_proba(df[MODEL_FEATURES])[:, 1]


def demo():
    REPORTS.mkdir(exist_ok=True)
    test = pd.read_parquet(ROOT / "data/splits/test.parquet")
    rng = np.random.default_rng(7)
    train = pd.read_parquet(ROOT / "data/splits/train.parquet")
    val = pd.read_parquet(ROOT / "data/splits/val.parquet")   # next-morning window, no injected drift

    amount_shift = test.copy()
    amount_shift["Amount"] *= 1.8                              # e.g. new high-ticket merchant mix
    amount_shift = add_features(amount_shift)

    v14_shift = test.copy()
    v14_shift["V14"] += 1.0 * train["V14"].std()                # upstream PCA / encoder change

    missing = test.copy()
    mask = rng.random(len(missing)) < 0.20                      # broken upstream field
    missing.loc[mask, "V3"] = np.nan

    scenarios = {
        "validation_window": val,
        "natural_test_window": test,
        "synthetic_amount_x1.8": amount_shift,
        "synthetic_V14_+1sd": v14_shift,
        "synthetic_V3_20pct_missing": missing,
    }
    results = {"naive_global_reference__natural_test_window": drift_report(test, _score(test), hour_matched=False)}
    print("naive (global reference) natural window:", results["naive_global_reference__natural_test_window"]["action"],
          results["naive_global_reference__natural_test_window"]["summary"])
    thr = json.loads((ART / "metadata.json").read_text())["primary"]["threshold"]
    from sklearn.metrics import average_precision_score
    for name, df in scenarios.items():
        sc = _score(df)
        r = drift_report(df, sc)
        # Label-based view (available in production only after chargebacks mature, ~30-90 days)
        y = df["Class"].to_numpy()
        flagged = sc >= thr
        r["flag_rate_pct"] = round(100 * float(flagged.mean()), 4)
        r["delayed_label_recall"] = round(float(flagged[y == 1].mean()), 4)
        r["delayed_label_pr_auc"] = round(float(average_precision_score(y, sc)), 4)
        results[name] = r
        top = sorted(r["features"], key=lambda x: -x["psi"])[:3]
        print(f"   flag_rate={r['flag_rate_pct']}% recall={r['delayed_label_recall']} pr_auc={r['delayed_label_pr_auc']}")
        print(f"{name:30s} action={r['action']:18s} score_psi={r['score_psi']:.3f} {r['summary']} "
              f"top={[(t['feature'], t['psi']) for t in top]}")
    # Injected shifts are judged against the natural window they were applied to
    base = {r["feature"]: r["psi"] for r in results["natural_test_window"]["features"]}
    for name in [k for k in results if k.startswith("synthetic")]:
        deltas = sorted(((r["feature"], round(r["psi"] - base[r["feature"]], 4))
                         for r in results[name]["features"]), key=lambda x: -x[1])[:3]
        results[name]["top_psi_increase_vs_natural"] = deltas
        print(f"  {name}: largest PSI increase vs natural window -> {deltas}")
    (REPORTS / "drift_report.json").write_text(json.dumps(results, indent=2))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from src.plot_style import apply as apply_style
    apply_style()
    show = ["natural_test_window", "synthetic_amount_x1.8", "synthetic_V14_+1sd", "synthetic_V3_20pct_missing"]
    feats = ["V3", "V4", "V12", "V14", "V17", "Amount", "log_amount", "hour_of_day"]
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    w = 0.2
    cols = ["tab:gray", "tab:orange", "tab:blue", "tab:purple"]
    names = {"natural_test_window": "Test window, unchanged", "synthetic_amount_x1.8": "Amount x 1.8",
             "synthetic_V14_+1sd": "V14 + 1 s.d.", "synthetic_V3_20pct_missing": "20% of V3 missing"}
    for k, sc in enumerate(show):
        m = {r["feature"]: r["psi"] for r in results[sc]["features"]}
        ax.bar(np.arange(len(feats)) + (k - 1.5) * w, [m[f] for f in feats], w, label=names[sc], color=cols[k])
    ax.axhline(PSI_WARN, color="goldenrod", ls="--", lw=1)
    ax.axhline(PSI_ALERT, color="red", ls="--", lw=1)
    ax.text(len(feats) - 0.5, PSI_ALERT, "alert (0.25)", va="bottom", ha="right", fontsize=8)
    ax.text(len(feats) - 0.5, PSI_WARN, "warning (0.10)", va="bottom", ha="right", fontsize=8)
    ax.set_xticks(range(len(feats)), feats, rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("PSI vs training data")
    ax.set_title("PSI of selected features")
    ax.set_yscale("symlog", linthresh=0.1)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout(), fig.savefig(REPORTS / "figures/drift_psi.png", dpi=200)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--current", type=Path)
    ap.add_argument("--demo", action="store_true")
    args = ap.parse_args(argv)
    if args.demo or not args.current:
        demo()
        return
    df = pd.read_parquet(args.current) if args.current.suffix == ".parquet" else pd.read_csv(args.current)
    if "hour_of_day" not in df:
        df = add_features(df)
    print(json.dumps(drift_report(df, _score(df)), indent=2))


if __name__ == "__main__":
    main()
