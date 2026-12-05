"""Model training, model selection on the validation window, and export.

Leakage rules enforced here:
  * every Pipeline is `fit` on the training partition only;
  * hyper-parameters and the decision threshold are chosen on validation;
  * the test partition is not touched (see evaluate.py).

Run:  python -m src.train
"""
from __future__ import annotations

import hashlib
import itertools
import json
import logging
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from src.data_pipeline import MODEL_FEATURES, TARGET, load_splits
from src.features import make_pipeline
from src.metrics import best_f1_threshold, classification_report

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
SEED = 42

GRID = {
    "learning_rate": [0.05, 0.1],
    "max_leaf_nodes": [15, 31],
    "max_iter": [200, 400],
    "class_weight": [None, "balanced"],
}

log = logging.getLogger("train")


def xy(df: pd.DataFrame):
    return df[MODEL_FEATURES], df[TARGET].to_numpy()


def fit_hgb(params: dict, X, y):
    est = HistGradientBoostingClassifier(
        **params, l2_regularization=1.0, early_stopping=False, random_state=SEED
    )
    return make_pipeline(est, scale=False).fit(X, y)


def fit_logreg(X, y):
    est = LogisticRegression(class_weight="balanced", C=0.1, max_iter=5000)
    return make_pipeline(est, scale=True).fit(X, y)


def reference_profile(X_train: pd.DataFrame, val_scores: np.ndarray, n_bins: int = 10) -> dict:
    """Training-time distribution snapshot used by drift monitoring (PSI)."""
    feats = {}
    for c in X_train.columns:
        edges = np.unique(np.quantile(X_train[c].dropna(), np.linspace(0, 1, n_bins + 1)))
        counts, _ = np.histogram(X_train[c].clip(edges[0], edges[-1]), bins=edges)
        feats[c] = {
            "edges": edges.tolist(),
            "proportions": (counts / counts.sum()).tolist(),
            "mean": float(X_train[c].mean()),
            "std": float(X_train[c].std()),
        }
    s_edges = np.unique(np.quantile(val_scores, np.linspace(0, 1, n_bins + 1)))
    s_counts, _ = np.histogram(np.clip(val_scores, s_edges[0], s_edges[-1]), bins=s_edges)
    return {
        "features": feats,
        "score": {"edges": s_edges.tolist(), "proportions": (s_counts / s_counts.sum()).tolist()},
    }


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ARTIFACTS.mkdir(exist_ok=True)
    train, val, _ = load_splits()
    X_tr, y_tr = xy(train)
    X_va, y_va = xy(val)
    log.info("train=%s (%d frauds)  val=%s (%d frauds)", X_tr.shape, y_tr.sum(), X_va.shape, y_va.sum())

    results = {}

    # ---- Baseline 0: prior-only dummy (what "99.8% accuracy" looks like) ----
    dummy = make_pipeline(DummyClassifier(strategy="prior"), scale=False).fit(X_tr, y_tr)
    s = dummy.predict_proba(X_va)[:, 1]
    results["dummy_prior"] = classification_report(y_va, s, threshold=0.5)

    # ---- Baseline 1: class-weighted logistic regression (also the fallback) ----
    t0 = time.perf_counter()
    logreg = fit_logreg(X_tr, y_tr)
    s_lr = logreg.predict_proba(X_va)[:, 1]
    thr_lr, _ = best_f1_threshold(y_va, s_lr)
    results["logreg_balanced"] = classification_report(y_va, s_lr, thr_lr)
    results["logreg_balanced"]["fit_seconds"] = round(time.perf_counter() - t0, 2)
    log.info("LogReg val PR-AUC=%.4f", results["logreg_balanced"]["pr_auc"])

    # ---- Main model: gradient boosted trees, small grid on validation PR-AUC ----
    grid_rows = []
    best = (-1.0, None, None)
    for values in itertools.product(*GRID.values()):
        params = dict(zip(GRID.keys(), values))
        t0 = time.perf_counter()
        pipe = fit_hgb(params, X_tr, y_tr)
        sc = pipe.predict_proba(X_va)[:, 1]
        ap = average_precision_score(y_va, sc)
        grid_rows.append({**params, "class_weight": str(params["class_weight"]),
                          "val_pr_auc": round(ap, 4), "fit_seconds": round(time.perf_counter() - t0, 2)})
        log.info("HGB %s -> val PR-AUC=%.4f", params, ap)
        if ap > best[0]:
            best = (ap, params, pipe)
    _, best_params, hgb = best
    s_hgb = hgb.predict_proba(X_va)[:, 1]
    thr_hgb, _ = best_f1_threshold(y_va, s_hgb)
    results["hgb_best"] = classification_report(y_va, s_hgb, thr_hgb)
    results["hgb_best"]["params"] = {**best_params, "class_weight": str(best_params["class_weight"])}
    log.info("Best HGB %s val PR-AUC=%.4f thr=%.4f", best_params, best[0], thr_hgb)

    # ---- Export ----
    joblib.dump(hgb, ARTIFACTS / "model.joblib")
    joblib.dump(logreg, ARTIFACTS / "fallback_logreg.joblib")
    profile = reference_profile(X_tr, s_hgb)
    (ARTIFACTS / "reference_profile.json").write_text(json.dumps(profile))
    train[MODEL_FEATURES].sample(20_000, random_state=SEED).to_parquet(
        ARTIFACTS / "reference_sample.parquet", index=False)

    data_hash = hashlib.sha256(pd.util.hash_pandas_object(train, index=False).values.tobytes()).hexdigest()[:16]
    version = datetime.now(timezone.utc).strftime("hgb-%Y%m%d-%H%M%S")
    metadata = {
        "model_version": version,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "features": MODEL_FEATURES,
        "primary": {"file": "model.joblib", "type": "HistGradientBoostingClassifier",
                    "params": results["hgb_best"]["params"], "threshold": thr_hgb},
        "fallback": {"file": "fallback_logreg.joblib", "type": "LogisticRegression(class_weight=balanced)",
                     "threshold": thr_lr},
        "train_fraud_prior": float(y_tr.mean()),
        # last-resort rule (no model): hold transactions above training p99.5 amount
        "rule_amount_cutoff": float(np.quantile(X_tr["Amount"], 0.995)),
        "train_rows": int(len(y_tr)),
        "train_data_sha256_16": data_hash,
        "env": {"python": platform.python_version(), "sklearn": sklearn.__version__},
    }
    (ARTIFACTS / "metadata.json").write_text(json.dumps(metadata, indent=2))
    reports = ROOT / "reports"
    reports.mkdir(exist_ok=True)
    (reports / "validation_results.json").write_text(json.dumps(results, indent=2))
    pd.DataFrame(grid_rows).to_csv(reports / "hgb_grid_search.csv", index=False)
    log.info("Artifacts written to %s (version %s)", ARTIFACTS, version)


if __name__ == "__main__":
    main()
