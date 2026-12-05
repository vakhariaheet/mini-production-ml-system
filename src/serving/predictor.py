"""Inference core shared by the REST API and the batch CLI.

Degradation chain (each level is tried only if the previous one fails):
  1. primary          HistGradientBoosting pipeline (best PR-AUC)
  2. fallback_logreg  class-weighted logistic regression pipeline (separate
                      artifact, ~10x cheaper, PR-AUC within a few points)
  3. rule_based       no model at all: return the training fraud prior and
                      flag only high-value transactions (Amount >= training
                      p99.5) for manual review. The service never 500s on a
                      scoring failure; it answers and says it is degraded.

A tiny circuit breaker stops hammering a broken primary: after
`CB_FAILURES` consecutive failures the primary is bypassed for `CB_COOLDOWN_S`.
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from threadpoolctl import ThreadpoolController

from src.data_pipeline import MODEL_FEATURES, PCA_COLS

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ARTIFACTS = Path(os.getenv("FRAUD_ARTIFACT_DIR", ROOT / "artifacts"))
CB_FAILURES = 3
CB_COOLDOWN_S = 30.0
# Requests at or below this many rows are scored single-threaded: spinning up
# the OpenMP pool costs more than it saves for tiny inputs (see report, 4.1).
SMALL_REQUEST_ROWS = 64

_RAW_ORDER = [*PCA_COLS, "Amount", "Time"]
_FEATS = np.array(MODEL_FEATURES)
assert MODEL_FEATURES == [*PCA_COLS, "Amount", "hour_of_day", "log_amount"]

log = logging.getLogger("predictor")


class ScoringError(RuntimeError):
    pass


class FraudPredictor:
    def __init__(self, artifact_dir: Path = DEFAULT_ARTIFACTS):
        artifact_dir = Path(artifact_dir)
        self.meta = json.loads((artifact_dir / "metadata.json").read_text())
        self.version: str = self.meta["model_version"]
        self.prior: float = self.meta["train_fraud_prior"]

        self.primary = self._safe_load(artifact_dir / self.meta["primary"]["file"])
        self.fallback = self._safe_load(artifact_dir / self.meta["fallback"]["file"])
        self.thr_primary = float(self.meta["primary"]["threshold"])
        self.thr_fallback = float(self.meta["fallback"]["threshold"])

        ref = self.primary or self.fallback
        if ref is not None:
            imp, clip = ref.named_steps["impute"], ref.named_steps["clip"]
            self.medians = dict(zip(MODEL_FEATURES, imp.statistics_))
            self.lower = dict(zip(MODEL_FEATURES, clip.lower_))
            self.upper = dict(zip(MODEL_FEATURES, clip.upper_))
            self._lo, self._hi = np.asarray(clip.lower_), np.asarray(clip.upper_)
        else:
            self.medians, self.lower, self.upper = {}, {}, {}
            self._lo = self._hi = None
        self._threads = ThreadpoolController()
        self.single_thread_small = os.getenv("FRAUD_SINGLE_THREAD_SMALL", "1") == "1"
        self.rule_amount_cutoff = float(self.meta.get("rule_amount_cutoff", 1000.0))

        # chaos switch used by tests/benchmark to exercise the fallback path
        self.chaos_primary_fail = os.getenv("FRAUD_CHAOS_PRIMARY_FAIL", "0") == "1"
        self._consecutive_failures = 0
        self._circuit_open_until = 0.0
        self._lock = threading.Lock()

    @staticmethod
    def _safe_load(path: Path):
        try:
            return joblib.load(path)
        except Exception:  # pragma: no cover - exercised manually
            log.exception("Failed to load artifact %s", path)
            return None

    # ------------------------------------------------------------------ utils
    @property
    def circuit_open(self) -> bool:
        return time.monotonic() < self._circuit_open_until

    def _record_primary(self, ok: bool):
        with self._lock:
            if ok:
                self._consecutive_failures = 0
                return
            self._consecutive_failures += 1
            if self._consecutive_failures >= CB_FAILURES:
                self._circuit_open_until = time.monotonic() + CB_COOLDOWN_S
                log.error("Circuit breaker OPEN for %.0fs after %d primary failures",
                          CB_COOLDOWN_S, self._consecutive_failures)

    def to_frame(self, records: list[dict]) -> tuple[pd.DataFrame, list[list[str]]]:
        """Build the model matrix and per-record data-quality warnings.

        Pure-numpy re-implementation of `data_pipeline.add_features` (pandas
        construction cost ~2 ms/request; this is ~0.1 ms). Equivalence with
        the training-time transform is asserted in tests/test_inference.py.
        """
        raw = np.array([[r.get(c) for c in _RAW_ORDER] for r in records], dtype=float)
        pca_amount, t = raw[:, :-1], raw[:, -1]
        hour = np.floor_divide(t, 3600) % 24
        log_amount = np.log1p(np.clip(pca_amount[:, -1], 0, None))
        Xn = np.column_stack([pca_amount, hour, log_amount])

        warnings: list[list[str]] = [[] for _ in range(len(Xn))]
        if self._lo is not None:
            na = np.isnan(Xn)
            oob = (Xn < self._lo) | (Xn > self._hi)
            for i in np.flatnonzero(na.any(axis=1)):
                warnings[i].append("imputed_missing:" + ",".join(_FEATS[na[i]]))
            for i in np.flatnonzero(oob.any(axis=1)):
                warnings[i].append("clipped_out_of_range:" + ",".join(_FEATS[oob[i]]))
        return pd.DataFrame(Xn, columns=MODEL_FEATURES), warnings

    # ---------------------------------------------------------------- scoring
    def _score_primary(self, X):
        if self.primary is None:
            raise ScoringError("primary model not loaded")
        if self.chaos_primary_fail:
            raise ScoringError("chaos: simulated primary failure")
        p = self.primary.predict_proba(X)[:, 1]
        if not np.all(np.isfinite(p)):
            raise ScoringError("primary produced non-finite scores")
        return p

    def _score_fallback(self, X):
        if self.fallback is None:
            raise ScoringError("fallback model not loaded")
        return self.fallback.predict_proba(X)[:, 1]

    def predict(self, records: list[dict]) -> list[dict]:
        if self.single_thread_small and len(records) <= SMALL_REQUEST_ROWS:
            with self._threads.limit(limits=1, user_api="openmp"):
                return self._predict(records)
        return self._predict(records)

    def _predict(self, records: list[dict]) -> list[dict]:
        X, warnings = self.to_frame(records)
        ids = [r["transaction_id"] for r in records]

        scores, used, thr = None, None, None
        if not self.circuit_open:
            try:
                scores, used, thr = self._score_primary(X), "primary", self.thr_primary
                self._record_primary(True)
            except Exception as e:
                log.warning("Primary scoring failed: %s", e)
                self._record_primary(False)
        if scores is None:
            try:
                scores, used, thr = self._score_fallback(X), "fallback_logreg", self.thr_fallback
            except Exception as e:
                log.error("Fallback scoring failed: %s", e)
        if scores is None:
            amount = X["Amount"].fillna(0).to_numpy()
            scores = np.full(len(X), self.prior)
            flags = amount >= self.rule_amount_cutoff
            return [
                {"transaction_id": i, "fraud_probability": float(s), "is_fraud": bool(f),
                 "threshold": 1.0,
                 "model_used": "rule_based", "model_version": self.version,
                 "warnings": w + ["degraded:rule_based_amount_cutoff"]}
                for i, s, f, w in zip(ids, scores, flags, warnings)
            ]
        return [
            {"transaction_id": i, "fraud_probability": float(s), "is_fraud": bool(s >= thr),
             "threshold": thr, "model_used": used, "model_version": self.version, "warnings": w}
            for i, s, w in zip(ids, scores, warnings)
        ]

    def health(self) -> dict:
        return {
            "status": "ok" if (self.primary is not None and not self.circuit_open
                               and not self.chaos_primary_fail) else "degraded",
            "model_version": self.version,
            "primary_loaded": self.primary is not None,
            "fallback_loaded": self.fallback is not None,
            "circuit_open": self.circuit_open,
        }
