"""Pydantic request/response contracts for the fraud scoring API.

Validation policy (what is rejected with HTTP 422 vs. accepted and repaired):
  * REJECT  unknown fields (typo / schema drift from a client)       -> extra="forbid"
  * REJECT  wrong types, e.g. "abc" or "12.5" as a string            -> strict floats
  * REJECT  NaN / +-Infinity                                          -> allow_inf_nan=False
  * REJECT  negative Amount or Time, absurd magnitudes (> 1e9)       -> bounds
  * REJECT  missing transaction_id / Time / Amount                    -> required
  * ACCEPT  missing PCA components V1..V28 (null or omitted)          -> median-imputed, flagged
  * ACCEPT  finite values outside the training range                  -> clipped, flagged
"""
from __future__ import annotations

from typing import Annotated, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, create_model

MAX_ABS = 1e9
MAX_BATCH = 1000

Feature = Annotated[Optional[float], Field(default=None, strict=True, ge=-MAX_ABS, le=MAX_ABS)]

_pca_fields = {f"V{i}": (Feature, None) for i in range(1, 29)}


class _TransactionBase(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    transaction_id: str = Field(..., min_length=1, max_length=64, description="Caller's record id")
    Time: float = Field(..., strict=True, ge=0, le=MAX_ABS,
                        description="Seconds since the start of the capture window")
    Amount: float = Field(..., strict=True, ge=0, le=MAX_ABS, description="Transaction amount (EUR)")


# V1..V28 are generated rather than hand-written 28 times; each is an optional
# finite float. The resulting model is a normal Pydantic class.
Transaction = create_model(
    "Transaction",
    __base__=_TransactionBase,
    __doc__="One card transaction to score.",
    **_pca_fields,
)


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    transactions: list[Transaction] = Field(..., min_length=1, max_length=MAX_BATCH)  # type: ignore[valid-type]


ModelUsed = Literal["primary", "fallback_logreg", "rule_based"]


class Prediction(BaseModel):
    transaction_id: str
    fraud_probability: float
    is_fraud: bool
    threshold: float
    model_used: ModelUsed
    model_version: str
    warnings: list[str] = []


class PredictResponse(Prediction):
    latency_ms: float


class BatchResponse(BaseModel):
    predictions: list[Prediction]
    n: int
    degraded: bool
    latency_ms: float


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_version: str
    primary_loaded: bool
    fallback_loaded: bool
    circuit_open: bool
    uptime_s: float
