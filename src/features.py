"""Stateful preprocessing: fitted on the TRAINING partition only.

Everything in here is an sklearn transformer, so it lives inside the
serialized Pipeline. `fit` only ever sees training rows; validation, test and
live traffic go through `transform` with the frozen training statistics.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class RangeClipper(BaseEstimator, TransformerMixin):
    """Clip each feature to the [min, max] range observed in training.

    Production guard against extreme outliers (e.g. an Amount of 1e12 sent by
    a buggy client). Tree models are already insensitive beyond the last split,
    but linear models would extrapolate wildly, so we clip explicitly. Because
    the bounds are the training min/max, training data itself is unchanged.
    """

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lower_ = np.nanmin(X, axis=0)
        self.upper_ = np.nanmax(X, axis=0)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return np.clip(X, self.lower_, self.upper_)


def build_preprocessor(scale: bool) -> list[tuple[str, object]]:
    """Median imputation -> range clipping [-> standard scaling]."""
    steps: list[tuple[str, object]] = [
        ("impute", SimpleImputer(strategy="median")),
        ("clip", RangeClipper()),
    ]
    if scale:
        steps.append(("scale", StandardScaler()))
    return steps


def make_pipeline(estimator, scale: bool) -> Pipeline:
    return Pipeline([*build_preprocessor(scale), ("model", estimator)])
