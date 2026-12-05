PY ?= .venv/bin/python

.PHONY: setup data train evaluate all serve test benchmark robustness drift batch

setup:      ; python3.11 -m venv .venv && $(PY) -m pip install -r requirements.txt
data:       ; $(PY) -m src.data_pipeline
train:      ; $(PY) -m src.train
evaluate:   ; $(PY) -m src.evaluate
serve:      ; $(PY) -m uvicorn src.serving.app:app --host 0.0.0.0 --port 8000
test:       ; $(PY) -m pytest -q
benchmark:  ; $(PY) -m src.serving.benchmark --n 1000
robustness: ; $(PY) -m src.serving.robustness
drift:      ; $(PY) -m src.monitoring.drift --demo
batch:      ; $(PY) -m src.serving.predict_batch --input data/splits/test.parquet --output reports/batch_predictions.csv
all: data train evaluate test robustness drift benchmark
