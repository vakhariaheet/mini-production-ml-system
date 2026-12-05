"""Metric helpers shared by training, evaluation and tests."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

# Illustrative business costs used for the cost-weighted view of errors.
# A missed fraud (FN) costs roughly the average fraudulent ticket (~$122 in
# this dataset) plus chargeback handling; a false alarm (FP) costs an analyst
# review / customer friction. The ratio, not the absolute value, matters.
COST_FN = 150.0
COST_FP = 5.0


def best_f1_threshold(y_true, scores) -> tuple[float, float]:
    """Threshold maximising F1 on the given (validation) data."""
    p, r, t = precision_recall_curve(y_true, scores)
    f1 = np.where(p + r > 0, 2 * p * r / (p + r + 1e-12), 0)[:-1]
    i = int(np.nanargmax(f1))
    return float(t[i]), float(f1[i])


def recall_at_precision(y_true, scores, min_precision: float) -> float:
    """Highest recall achievable while keeping precision >= min_precision."""
    p, r, _ = precision_recall_curve(y_true, scores)
    ok = p >= min_precision
    return float(r[ok].max()) if ok.any() else 0.0


def classification_report(y_true, scores, threshold: float) -> dict:
    y_true = np.asarray(y_true)
    pred = (np.asarray(scores) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "pr_auc": float(average_precision_score(y_true, scores)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "f1_macro": float(f1_score(y_true, pred, average="macro", zero_division=0)),
        "recall_at_p80": recall_at_precision(y_true, scores, 0.80),
        "recall_at_p90": recall_at_precision(y_true, scores, 0.90),
        "accuracy": float(accuracy_score(y_true, pred)),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "expected_cost": float(fn * COST_FN + fp * COST_FP),
    }
