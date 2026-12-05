"""Ingestion, feature engineering and leak-free temporal splitting.

Dataset: "Credit Card Fraud Detection" (ULB / Worldline, Sept 2013, European
card holders). 284,807 transactions over ~48h, 492 frauds (0.172%).
Features V1..V28 are PCA components (already anonymised by the data owner),
plus `Time` (seconds since the first transaction) and `Amount`.

Source: the public mirror used by the TensorFlow "imbalanced data" tutorial
(identical to Kaggle `mlg-ulb/creditcardfraud`). It needs no API credentials,
which keeps the pipeline reproducible with a single command. (The OpenML copy,
id 1597, drops the `Time` column, which we need for a temporal split.)

Run:  python -m src.data_pipeline
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_PATH = DATA_DIR / "creditcard.parquet"
SPLIT_DIR = DATA_DIR / "splits"

DATA_URL = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
EXPECTED_ROWS = 284_807
TARGET = "Class"
ID_COL = "transaction_id"
PCA_COLS = [f"V{i}" for i in range(1, 29)]
RAW_FEATURES = ["Time", *PCA_COLS, "Amount"]

# Model features. Raw `Time` is deliberately NOT a model feature: it is an
# absolute offset from the start of the capture window, so its values at
# serving time are never seen in training (pure extrapolation). We keep only
# the cyclical hour-of-day signal derived from it.
ENGINEERED = ["hour_of_day", "log_amount"]
MODEL_FEATURES = [*PCA_COLS, "Amount", *ENGINEERED]

# Temporal split fractions (ordered by Time): train | validation | test
SPLIT_FRACTIONS = (0.60, 0.20, 0.20)

log = logging.getLogger("data_pipeline")


def download(force: bool = False) -> pd.DataFrame:
    """Fetch the raw dataset once and cache it as Parquet."""
    if RAW_PATH.exists() and not force:
        log.info("Using cached raw data at %s", RAW_PATH)
        return pd.read_parquet(RAW_PATH)

    log.info("Downloading %s ...", DATA_URL)
    df = pd.read_csv(DATA_URL)
    if len(df) != EXPECTED_ROWS or list(df.columns) != [*RAW_FEATURES, TARGET]:
        raise ValueError(f"Unexpected dataset shape/columns: {df.shape}")
    df[RAW_FEATURES] = df[RAW_FEATURES].astype("float64")
    df[TARGET] = df[TARGET].astype(int)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(RAW_PATH, index=False)
    log.info("Saved %d rows to %s", len(df), RAW_PATH)
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Basic hygiene: stable ordering, exact-duplicate removal, record ids."""
    n0 = len(df)
    df = df.sort_values("Time", kind="mergesort").reset_index(drop=True)
    df = df.drop_duplicates(subset=RAW_FEATURES + [TARGET]).reset_index(drop=True)
    log.info("Dropped %d exact duplicate rows", n0 - len(df))
    df.insert(0, ID_COL, [f"txn_{i:06d}" for i in range(len(df))])
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Stateless, row-wise feature engineering.

    Every transform here depends only on the row itself (no dataset statistics),
    so it is identical at train and serve time and cannot leak. Anything that
    needs statistics (imputation, clipping, scaling) lives in the sklearn
    Pipeline and is fitted on the training partition only (see train.py).
    """
    out = df.copy()
    out["hour_of_day"] = (out["Time"] // 3600) % 24
    out["log_amount"] = np.log1p(out["Amount"].clip(lower=0))
    return out


def temporal_split(df: pd.DataFrame, fractions=SPLIT_FRACTIONS):
    """Strict time-cutoff split: no validation/test row precedes a training row."""
    assert abs(sum(fractions) - 1) < 1e-9
    n = len(df)
    c1 = int(n * fractions[0])
    c2 = int(n * (fractions[0] + fractions[1]))
    train, val, test = df.iloc[:c1], df.iloc[c1:c2], df.iloc[c2:]
    assert train["Time"].max() <= val["Time"].min()
    assert val["Time"].max() <= test["Time"].min()
    return train.copy(), val.copy(), test.copy()


def split_summary(parts: dict[str, pd.DataFrame]) -> dict:
    return {
        name: {
            "rows": int(len(p)),
            "frauds": int(p[TARGET].sum()),
            "fraud_rate_pct": round(100 * p[TARGET].mean(), 4),
            "time_start_h": round(p["Time"].min() / 3600, 2),
            "time_end_h": round(p["Time"].max() / 3600, 2),
        }
        for name, p in parts.items()
    }


def load_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return tuple(pd.read_parquet(SPLIT_DIR / f"{s}.parquet") for s in ("train", "val", "test"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force-download", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    df = add_features(clean(download(args.force_download)))
    train, val, test = temporal_split(df)
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    for name, part in (("train", train), ("val", val), ("test", test)):
        part.to_parquet(SPLIT_DIR / f"{name}.parquet", index=False)

    summary = split_summary({"train": train, "val": val, "test": test})
    (SPLIT_DIR / "split_summary.json").write_text(json.dumps(summary, indent=2))
    log.info("Split summary:\n%s", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
