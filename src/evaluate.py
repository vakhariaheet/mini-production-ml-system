"""Final, one-shot evaluation on the held-out (latest-in-time) test window.

Thresholds come from metadata.json (tuned on validation); nothing is refit
here except the split ablation, which deliberately re-trains on a random
stratified split to quantify the optimism of ignoring time.

Run:  python -m src.evaluate
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score, precision_recall_curve  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from src.data_pipeline import MODEL_FEATURES, TARGET, load_splits  # noqa: E402
from src.metrics import best_f1_threshold, classification_report  # noqa: E402
from src.train import ARTIFACTS, SEED, fit_hgb  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
FIG = REPORTS / "figures"
log = logging.getLogger("evaluate")

from src.plot_style import COLORS, apply as apply_style  # noqa: E402

PALETTE = {"hgb": COLORS["main"], "logreg": COLORS["alt"], "dummy": COLORS["grey"]}


def split_ablation(train, val, test, params) -> dict:
    """Same model/config, random stratified split vs. temporal split."""
    full = pd.concat([train, val, test], ignore_index=True)
    tr, te = train_test_split(full, test_size=0.2, stratify=full[TARGET], random_state=SEED)
    tr, va = train_test_split(tr, test_size=0.25, stratify=tr[TARGET], random_state=SEED)
    pipe = fit_hgb(params, tr[MODEL_FEATURES], tr[TARGET])
    thr, _ = best_f1_threshold(va[TARGET], pipe.predict_proba(va[MODEL_FEATURES])[:, 1])
    s = pipe.predict_proba(te[MODEL_FEATURES])[:, 1]
    return classification_report(te[TARGET], s, thr)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    FIG.mkdir(parents=True, exist_ok=True)
    meta = json.loads((ARTIFACTS / "metadata.json").read_text())
    train, val, test = load_splits()
    X_te, y_te = test[MODEL_FEATURES], test[TARGET].to_numpy()

    hgb = joblib.load(ARTIFACTS / meta["primary"]["file"])
    lr = joblib.load(ARTIFACTS / meta["fallback"]["file"])
    prior = meta["train_fraud_prior"]

    scores = {
        "hgb": hgb.predict_proba(X_te)[:, 1],
        "logreg": lr.predict_proba(X_te)[:, 1],
        "dummy": np.full(len(y_te), prior),
    }
    report = {
        "test_rows": int(len(y_te)), "test_frauds": int(y_te.sum()),
        "models": {
            "dummy_prior": classification_report(y_te, scores["dummy"], 0.5),
            "logreg_balanced": classification_report(y_te, scores["logreg"], meta["fallback"]["threshold"]),
            "hgb_balanced": classification_report(y_te, scores["hgb"], meta["primary"]["threshold"]),
        },
    }

    # Bootstrap 95% CI for PR-AUC (test has few positives -> show uncertainty)
    rng = np.random.default_rng(SEED)
    ci = {}
    for name in ("hgb", "logreg"):
        vals = []
        for _ in range(500):
            idx = rng.integers(0, len(y_te), len(y_te))
            if y_te[idx].sum() == 0:
                continue
            vals.append(average_precision_score(y_te[idx], scores[name][idx]))
        ci[name] = [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]
    report["pr_auc_bootstrap_95ci"] = ci

    log.info("Running stratified-random split ablation ...")
    report["ablation_random_stratified_split_hgb"] = split_ablation(train, val, test, {
        **meta["primary"]["params"],
        "class_weight": None if meta["primary"]["params"]["class_weight"] == "None"
        else meta["primary"]["params"]["class_weight"],
    })

    (REPORTS / "test_metrics.json").write_text(json.dumps(report, indent=2))
    log.info(json.dumps(report["models"], indent=2))

    # ---------------- Figures ----------------
    apply_style()

    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    for name, label in (("hgb", "Gradient boosting"), ("logreg", "Logistic regression")):
        p, r, _ = precision_recall_curve(y_te, scores[name])
        ap = report["models"]["hgb_balanced" if name == "hgb" else "logreg_balanced"]["pr_auc"]
        ax.plot(r, p, color=PALETTE[name], lw=1.4, label=f"{label} (PR-AUC {ap:.3f})")
    ax.axhline(y_te.mean(), color=PALETTE["dummy"], ls="--", lw=1.2,
               label=f"Dummy (PR-AUC {y_te.mean():.4f})")
    m = report["models"]["hgb_balanced"]
    ax.scatter([m["recall"]], [m["precision"]], color=PALETTE["hgb"], zorder=5, s=40,
               edgecolor="white", label="Chosen threshold")
    ax.set_xlabel("Recall"), ax.set_ylabel("Precision"), ax.set_ylim(0, 1.02)
    ax.set_title("Precision-Recall Curve (Test Set)"), ax.grid(alpha=0.3)
    ax.legend(loc="lower left", fontsize=9)
    fig.tight_layout(), fig.savefig(FIG / "pr_curve.png", dpi=200), plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1))
    for ax, key, title in ((axes[0], "logreg_balanced", "Logistic regression"),
                           (axes[1], "hgb_balanced", "Gradient boosting")):
        mm = report["models"][key]
        cm = np.array([[mm["tn"], mm["fp"]], [mm["fn"], mm["tp"]]])
        ax.imshow(np.log1p(cm), cmap="Blues", vmin=0, vmax=np.log1p(cm).max() * 1.4)
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, f"{v:,}", ha="center", va="center",
                    color="#000", fontsize=11)
        ax.set_xticks([0, 1], ["Pred. genuine", "Pred. fraud"]), ax.set_yticks([0, 1], ["Genuine", "Fraud"])
        ax.set_title(title, fontsize=10)
    fig.tight_layout(), fig.savefig(FIG / "confusion_matrices.png", dpi=200), plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    bins = np.linspace(0, 1, 41)
    ax.hist(scores["hgb"][y_te == 0], bins=bins, color=COLORS["light"], label="Genuine", log=True)
    ax.hist(scores["hgb"][y_te == 1], bins=bins, color=COLORS["main"], alpha=0.85, label="Fraud", log=True)
    ax.axvline(meta["primary"]["threshold"], color="#111", ls="--", lw=1, label="Threshold")
    ax.set_xlabel("Predicted fraud probability"), ax.set_ylabel("Count (log)")
    ax.legend(fontsize=8)
    fig.tight_layout(), fig.savefig(FIG / "score_hist.png", dpi=200), plt.close(fig)
    log.info("Figures written to %s", FIG)


if __name__ == "__main__":
    main()
