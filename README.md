# Mini Production ML System — Real-Time Card Fraud Scoring

End-to-end, leak-free fraud detection system (Option B): temporal data split →
train-only preprocessing → class-weighted gradient boosting → serialized
pipelines → FastAPI service with schema validation and a 3-level fallback chain
→ latency profiling → drift monitoring.

| | |
|---|---|
| Dataset | ULB/Worldline credit-card transactions, 284,807 rows, 0.17 % fraud (auto-downloaded) |
| Primary model | `HistGradientBoostingClassifier(class_weight="balanced")` in an sklearn `Pipeline` |
| Fallback | class-weighted Logistic Regression → rule-based (no model) |
| Test PR-AUC (temporal hold-out) | **0.789** (95 % CI 0.70–0.87) vs. 0.747 LogReg, 0.0013 prior |
| Operating point (val-tuned) | precision 0.87, recall 0.70, 8 false alarms per 56.7k transactions |
| API latency, 1 000 sequential requests | **p50 2.0 ms · p95 2.2 ms · p99 2.5 ms** |
| Batch CLI throughput | ~95 000 records/s |

## Quick start

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # pinned versions, Python 3.11

python -m src.data_pipeline              # download + clean + temporal split  (~20 s)
python -m src.train                      # grid search on validation, export artifacts (~2 min)
python -m src.evaluate                   # one-shot test metrics + figures
pytest -q                                # 27 tests
```

Or with `make`: `make setup && make all`.

Serialized artifacts are committed in `artifacts/`, so the API can be started
without retraining (the data download is only needed for training,
evaluation, tests and benchmarks).

## Online scoring (FastAPI)

```bash
uvicorn src.serving.app:app --host 0.0.0.0 --port 8000
# docs: http://localhost:8000/docs
```

```bash
curl -s localhost:8000/health
```

```bash
curl -s -X POST localhost:8000/predict -H 'content-type: application/json' -d '{
  "transaction_id": "demo-1", "Time": 150000, "Amount": 1.0,
  "V1": -2.3, "V2": 1.9, "V3": -1.6, "V4": 3.9, "V5": -0.5, "V6": -1.4, "V7": -2.3,
  "V8": 1.3, "V9": -2.8, "V10": -2.7, "V11": 3.2, "V12": -2.9, "V13": -0.6, "V14": -4.3,
  "V15": 0.4, "V16": -1.1, "V17": -2.8, "V18": -0.02, "V19": 0.4, "V20": 0.1,
  "V21": 0.5, "V22": -0.04, "V23": -0.5, "V24": 0.04, "V25": 0.2, "V26": 0.2,
  "V27": 0.26, "V28": 0.14 }'
```

```bash
curl -s localhost:8000/metrics
```

`POST /predict/batch` takes `{"transactions": [...]}` (1–1000 records).

Response:

```json
{"transaction_id": "demo-1", "fraud_probability": 0.99, "is_fraud": true, "threshold": 0.924,
 "model_used": "primary", "model_version": "hgb-...", "warnings": [], "latency_ms": 1.1}
```

Validation policy: unknown fields, string numbers, NaN/Infinity, negative
amounts, values beyond ±1e9 and missing `transaction_id`/`Time`/`Amount` are
rejected with **422**. Missing `V1..V28` are median-imputed, and values outside
the training range are clipped. Both are accepted and reported in `warnings`.

### Docker (optional)

```bash
docker build -t fraud-api . && docker run -p 8000:8000 fraud-api
```

## Batch scoring

```bash
python -m src.serving.predict_batch --input data/splits/test.parquet --output reports/batch_predictions.csv
```

Accepts CSV or Parquet. Invalid rows are written to `*.rejected.csv` with a
reason. Logs a JSON run summary (rows, rejected, flagged, records/sec).

## Operational analysis

```bash
python -m src.serving.benchmark --n 1000   # p50/p95/p99 for 8 scenarios -> reports/benchmark.json
```

```bash
python -m src.serving.robustness           # 21 edge cases -> reports/robustness.json
```

```bash
python -m src.monitoring.drift --demo      # PSI/KS on natural + synthetic drift -> reports/drift_report.json
```

```bash
python -m src.monitoring.drift --current some_window.parquet   # monitor any traffic window
```

Fallback modes can be exercised with `FRAUD_CHAOS_PRIMARY_FAIL=1 uvicorn ...`.

## Repository layout

```
├── README.md  requirements.txt  Makefile  Dockerfile
├── data/                         # raw + splits (generated, git-ignored)
├── artifacts/                    # model.joblib, fallback_logreg.joblib, metadata.json,
│                                 # reference_profile.json, reference_sample.parquet
├── src/
│   ├── data_pipeline.py          # ingestion, cleaning, stateless features, temporal split
│   ├── features.py               # train-only preprocessing (imputer, RangeClipper, scaler)
│   ├── metrics.py                # PR-AUC, recall@precision, cost, threshold tuning
│   ├── train.py                  # baselines, grid search on validation, export
│   ├── evaluate.py               # one-shot test evaluation, CIs, split ablation, figures
│   ├── serving/
│   │   ├── app.py                # FastAPI: /health /predict /predict/batch /metrics
│   │   ├── schemas.py            # Pydantic contracts
│   │   ├── predictor.py          # inference core + fallback chain + circuit breaker
│   │   ├── predict_batch.py      # batch CLI
│   │   ├── benchmark.py          # latency/throughput profiling
│   │   └── robustness.py         # edge-case matrix
│   └── monitoring/drift.py       # PSI / KS / data-quality drift monitor
├── tests/                        # schemas, leakage guards, inference integrity, API, fallbacks
└── reports/                      # metrics JSON, benchmark, drift, figures, final PDF
```

## Reproducibility notes

* Seeds are fixed (`random_state=42`). A clean rerun reproduces all model metrics exactly.
* Raw data source: `https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv`
  (public mirror of Kaggle `mlg-ulb/creditcardfraud`, Open Database License).
* LightGBM was not used because its macOS wheel needs a system `libomp`.
  scikit-learn's histogram GBM uses the same algorithm with no system dependencies.
