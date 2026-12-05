"""Batch scoring CLI (near-real-time / back-fill path).

Reads an unseen CSV or Parquet file, validates required columns, scores in
vectorised chunks with the same FraudPredictor (and fallback chain) used by
the API, and writes predictions keyed by transaction_id.

Usage:
  python -m src.serving.predict_batch --input data/splits/test.parquet \
         --output reports/batch_predictions.csv
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_pipeline import ID_COL, PCA_COLS
from src.serving.predictor import FraudPredictor

log = logging.getLogger("predict_batch")
REQUIRED = ["Time", "Amount"]


def read_any(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.suffix in (".csv", ".gz"):
        return pd.read_csv(path)
    raise ValueError(f"Unsupported input format: {path.suffix}")


def validate(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split into scorable rows and rejected rows (with a reason)."""
    missing = [c for c in REQUIRED if c not in df]
    if missing:
        raise ValueError(f"Input is missing required columns: {missing}")
    if ID_COL not in df:
        log.warning("No %s column; generating row ids", ID_COL)
        df = df.assign(**{ID_COL: [f"row_{i}" for i in range(len(df))]})
    for c in PCA_COLS:
        if c not in df:
            df[c] = np.nan
    num = df[REQUIRED + PCA_COLS].apply(pd.to_numeric, errors="coerce")
    bad = num[REQUIRED].isna().any(axis=1) | (num[REQUIRED] < 0).any(axis=1) | \
        ~np.isfinite(num.fillna(0)).all(axis=1)
    df = df.assign(**{c: num[c] for c in num})
    rejected = df.loc[bad, [ID_COL]].assign(reason="invalid_or_missing_Time_Amount_or_non_finite")
    return df.loc[~bad], rejected


def run(input_path: Path, output_path: Path, chunk_size: int = 50_000) -> dict:
    t0 = time.perf_counter()
    predictor = FraudPredictor()
    df = read_any(input_path)
    n_in = len(df)
    ok, rejected = validate(df)
    log.info("Loaded %d rows (%d valid, %d rejected) from %s", n_in, len(ok), len(rejected), input_path)

    cols = [ID_COL, "Time", "Amount", *PCA_COLS]
    out_parts = []
    t_score = time.perf_counter()
    for start in range(0, len(ok), chunk_size):
        chunk = ok.iloc[start:start + chunk_size][cols]
        records = chunk.astype(object).where(chunk.notna(), None).to_dict("records")
        preds = predictor.predict(records)
        out_parts.append(pd.DataFrame(preds))
        log.info("Scored rows %d-%d", start, start + len(chunk) - 1)
    score_s = time.perf_counter() - t_score

    out = pd.concat(out_parts, ignore_index=True) if out_parts else pd.DataFrame()
    if len(out):
        out["warnings"] = out["warnings"].map(lambda w: ";".join(w))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_path, index=False)
    if len(rejected):
        rejected.to_csv(output_path.with_suffix(".rejected.csv"), index=False)

    summary = {
        "input": str(input_path), "output": str(output_path),
        "rows_in": n_in, "rows_scored": int(len(out)), "rows_rejected": int(len(rejected)),
        "flagged_fraud": int(out["is_fraud"].sum()) if len(out) else 0,
        "model_used": out["model_used"].value_counts().to_dict() if len(out) else {},
        "scoring_seconds": round(score_s, 3),
        "records_per_sec": round(len(out) / score_s, 1) if score_s > 0 else None,
        "wall_seconds": round(time.perf_counter() - t0, 3),
        "status": "success",
    }
    log.info(json.dumps(summary))
    return summary


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(description="Batch fraud scoring")
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--chunk-size", type=int, default=50_000)
    args = ap.parse_args(argv)
    try:
        run(args.input, args.output, args.chunk_size)
    except Exception:
        log.exception("Batch scoring FAILED")
        sys.exit(1)


if __name__ == "__main__":
    main()
