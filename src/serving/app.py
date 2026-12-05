"""FastAPI online scoring service.

Endpoints
  GET  /health          liveness + model status (503 only if no model at all)
  POST /predict         score one transaction
  POST /predict/batch   score up to 1000 transactions in one vectorised call
  GET  /metrics         in-process counters and rolling latency percentiles

Run:  uvicorn src.serving.app:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import json
import logging
import time
import uuid
from collections import Counter, deque
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from src.serving.predictor import FraudPredictor
from src.serving.schemas import (
    BatchRequest,
    BatchResponse,
    HealthResponse,
    PredictResponse,
    Transaction,
)

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("fraud_api")

STATE: dict = {"predictor": None, "started": time.time()}
LAT = deque(maxlen=10_000)          # rolling window of server-side latencies (ms)
COUNTS: Counter = Counter()


@asynccontextmanager
async def lifespan(_: FastAPI):
    STATE["predictor"] = FraudPredictor()
    log.info(json.dumps({"event": "startup", **STATE["predictor"].health()}))
    yield


app = FastAPI(title="Card Fraud Scoring API", version="1.0.0", lifespan=lifespan)


@app.middleware("http")
async def access_log(request: Request, call_next):
    rid = request.headers.get("x-request-id", uuid.uuid4().hex[:12])
    t0 = time.perf_counter()
    response = await call_next(request)
    ms = (time.perf_counter() - t0) * 1000
    response.headers["x-request-id"] = rid
    response.headers["x-latency-ms"] = f"{ms:.3f}"
    if request.url.path.startswith("/predict"):
        LAT.append(ms)
        COUNTS[f"http_{response.status_code}"] += 1
    log.info(json.dumps({"event": "request", "rid": rid, "path": request.url.path,
                         "status": response.status_code, "latency_ms": round(ms, 3)}))
    return response


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    COUNTS["validation_errors"] += 1
    errors = [{"loc": ".".join(str(p) for p in e["loc"]), "msg": e["msg"], "type": e["type"]}
              for e in exc.errors()][:20]
    return JSONResponse(status_code=422, content={"error": "invalid_payload", "details": errors})


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception):  # pragma: no cover
    COUNTS["internal_errors"] += 1
    log.exception("Unhandled error")
    return JSONResponse(status_code=500, content={"error": "internal_error"})


@app.get("/health", response_model=HealthResponse)
def health():
    p: FraudPredictor = STATE["predictor"]
    body = {**p.health(), "uptime_s": round(time.time() - STATE["started"], 1)}
    code = 200 if (p.primary or p.fallback) else 503
    return JSONResponse(status_code=code, content=body)


def _track(preds: list[dict]):
    for pr in preds:
        COUNTS[f"model_{pr['model_used']}"] += 1
        COUNTS["flagged_fraud"] += pr["is_fraud"]
        if pr["warnings"]:
            COUNTS["records_with_warnings"] += 1


@app.post("/predict", response_model=PredictResponse)
def predict(txn: Transaction):  # type: ignore[valid-type]
    t0 = time.perf_counter()
    pred = STATE["predictor"].predict([txn.model_dump()])[0]
    _track([pred])
    return {**pred, "latency_ms": round((time.perf_counter() - t0) * 1000, 3)}


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(req: BatchRequest):
    t0 = time.perf_counter()
    preds = STATE["predictor"].predict([t.model_dump() for t in req.transactions])
    _track(preds)
    return {"predictions": preds, "n": len(preds),
            "degraded": any(p["model_used"] != "primary" for p in preds),
            "latency_ms": round((time.perf_counter() - t0) * 1000, 3)}


@app.get("/metrics")
def metrics():
    lat = np.array(LAT) if LAT else np.array([0.0])
    return {"counts": dict(COUNTS), "window": len(LAT),
            "latency_ms": {q: round(float(np.percentile(lat, int(q[1:]))), 3)
                           for q in ("p50", "p95", "p99")}}
