"""End-to-end API tests through FastAPI's TestClient."""
import pytest
from fastapi.testclient import TestClient

from src.serving.robustness import cases, run_case
from tests.conftest import needs_artifacts

pytestmark = needs_artifacts


@pytest.fixture(scope="module")
def client():
    from src.serving.app import app
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["primary_loaded"] and body["fallback_loaded"]


def test_predict_known_fraud(client, base_payload):
    r = client.post("/predict", json=base_payload)
    assert r.status_code == 200
    body = r.json()
    assert body["transaction_id"] == "edge-1"
    assert body["is_fraud"] is True and body["model_used"] == "primary"
    assert "x-request-id" in r.headers


def test_batch_endpoint(client, base_payload):
    txns = [{**base_payload, "transaction_id": f"b{i}"} for i in range(5)]
    r = client.post("/predict/batch", json={"transactions": txns})
    assert r.status_code == 200
    body = r.json()
    assert body["n"] == 5 and not body["degraded"]
    assert [p["transaction_id"] for p in body["predictions"]] == [f"b{i}" for i in range(5)]


def test_robustness_matrix(client, base_payload):
    for name, body, expected in cases(base_payload):
        res = run_case(client, name, body)
        assert res["status"] == expected, (name, res)


def test_imputation_and_clipping_are_flagged(client, base_payload):
    body = {**base_payload, "V14": None, "Amount": 1e8}
    w = client.post("/predict", json=body).json()["warnings"]
    assert any(x.startswith("imputed_missing:V14") for x in w)
    assert any("Amount" in x and x.startswith("clipped_out_of_range") for x in w)


def test_metrics_endpoint_counts(client):
    m = client.get("/metrics").json()
    assert m["counts"].get("http_200", 0) > 0
    assert m["counts"].get("validation_errors", 0) > 0
    assert set(m["latency_ms"]) == {"p50", "p95", "p99"}
