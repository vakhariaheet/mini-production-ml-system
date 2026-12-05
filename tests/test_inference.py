"""Inference integrity, leakage guards and fallback behaviour."""
import numpy as np
import pandas as pd
import pytest

from src.data_pipeline import MODEL_FEATURES, add_features, temporal_split
from src.features import RangeClipper
from tests.conftest import ROOT, needs_artifacts


# ----------------------------------------------------------- leakage guards
def test_temporal_split_has_no_lookahead():
    df = pd.DataFrame({"Time": np.arange(1000, dtype=float), "Class": 0})
    tr, va, te = temporal_split(df)
    assert tr["Time"].max() <= va["Time"].min() <= va["Time"].max() <= te["Time"].min()
    assert len(tr) + len(va) + len(te) == len(df)


def test_range_clipper_uses_only_fit_data():
    c = RangeClipper().fit(np.array([[0.0], [10.0]]))
    assert c.transform(np.array([[-5.0], [5.0], [50.0]])).ravel().tolist() == [0.0, 5.0, 10.0]


@needs_artifacts
def test_preprocessing_statistics_come_from_train_only():
    import joblib
    pipe = joblib.load(ROOT / "artifacts/model.joblib")
    train = pd.read_parquet(ROOT / "data/splits/train.parquet")
    test = pd.read_parquet(ROOT / "data/splits/test.parquet")
    med = pipe.named_steps["impute"].statistics_
    np.testing.assert_allclose(med, train[MODEL_FEATURES].median().to_numpy())
    np.testing.assert_allclose(pipe.named_steps["clip"].upper_, train[MODEL_FEATURES].max().to_numpy())
    # sanity: the full dataset would have given different statistics
    full = pd.concat([train, test])
    assert not np.allclose(pipe.named_steps["clip"].upper_, full[MODEL_FEATURES].max().to_numpy())


# ------------------------------------------------------- inference integrity
@pytest.fixture(scope="module")
def predictor():
    from src.serving.predictor import FraudPredictor
    return FraudPredictor()


@pytest.fixture(scope="module")
def test_records():
    t = pd.read_parquet(ROOT / "data/splits/test.parquet").head(500)
    cols = ["transaction_id", "Time", "Amount", *[f"V{i}" for i in range(1, 29)]]
    return t, t[cols].to_dict("records")


@needs_artifacts
def test_serving_features_match_training_features(predictor, test_records):
    t, recs = test_records
    X, warns = predictor.to_frame(recs)
    expected = add_features(t)[MODEL_FEATURES]
    np.testing.assert_allclose(X.to_numpy(), expected.to_numpy())
    assert list(X.columns) == MODEL_FEATURES


@needs_artifacts
def test_api_scores_equal_offline_scores(predictor, test_records):
    import joblib
    t, recs = test_records
    offline = joblib.load(ROOT / "artifacts/model.joblib").predict_proba(t[MODEL_FEATURES])[:, 1]
    online = np.array([p["fraud_probability"] for p in predictor.predict(recs)])
    np.testing.assert_allclose(online, offline, rtol=1e-9)
    # single-row path (single-threaded) must agree with the batch path
    assert predictor.predict(recs[:1])[0]["fraud_probability"] == pytest.approx(offline[0])


@needs_artifacts
def test_outputs_are_valid_probabilities(predictor, test_records):
    _, recs = test_records
    preds = predictor.predict(recs)
    p = np.array([x["fraud_probability"] for x in preds])
    assert np.all((p >= 0) & (p <= 1))
    assert all(x["model_used"] == "primary" for x in preds)
    assert [x["transaction_id"] for x in preds] == [r["transaction_id"] for r in recs]


# ---------------------------------------------------------------- fallbacks
@needs_artifacts
def test_fallback_chain_and_circuit_breaker(test_records):
    from src.serving import predictor as pm
    _, recs = test_records
    p = pm.FraudPredictor()
    p.chaos_primary_fail = True
    for _ in range(pm.CB_FAILURES):
        assert p.predict(recs[:2])[0]["model_used"] == "fallback_logreg"
    assert p.circuit_open
    assert p.health()["status"] == "degraded"

    p.fallback = None
    out = p.predict([{**recs[0], "Amount": 5000.0}, {**recs[1], "Amount": 1.0}])
    assert [o["model_used"] for o in out] == ["rule_based", "rule_based"]
    assert [o["is_fraud"] for o in out] == [True, False]   # only high-value is held
