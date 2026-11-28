"""End-to-end API contract tests (FastAPI TestClient, real artifacts)."""
from serving.app import STATE
from tests.conftest import CONTRACT_TEST_BUDGET_MS
from src.config import RAW_INPUT_FEATURES


def test_health_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok" and r.json()["primary_loaded"]


def test_predict_happy_path(client, valid_payload):
    r = client.post("/predict", json=valid_payload)
    assert r.status_code == 200
    body = r.json()
    assert body["transaction_id"] == "t-1"
    assert 0 <= body["fraud_probability"] <= 1
    assert body["decision"] in {"APPROVE", "REVIEW"} and body["scorer"] == "primary"
    assert "X-Request-ID" in r.headers and "X-Process-Time-ms" in r.headers


def test_predict_malformed_returns_structured_422(client, valid_payload):
    valid_payload.pop("Amount")
    valid_payload["V1"] = "abc"
    r = client.post("/predict", json=valid_payload)
    assert r.status_code == 422
    body = r.json()
    assert body["error_code"] == "INVALID_PAYLOAD"
    assert {tuple(d["loc"])[-1] for d in body["details"]} >= {"Amount", "V1"}


def test_predict_non_json_body_422(client):
    r = client.post("/predict", content=b"not json", headers={"content-type": "application/json"})
    assert r.status_code == 422


def test_batch_endpoint(client, sample_df):
    recs = sample_df.head(50)[["transaction_id", *RAW_INPUT_FEATURES]].to_dict(orient="records")
    r = client.post("/predict/batch", json={"transactions": recs})
    assert r.status_code == 200 and r.json()["n"] == 50
    assert [p["transaction_id"] for p in r.json()["predictions"]] == [x["transaction_id"] for x in recs]


def test_degraded_mode_uses_fallback(client, valid_payload):
    svc = STATE["service"]
    svc.force_fallback = True
    try:
        assert client.get("/health").json()["status"] == "degraded"
        body = client.post("/predict", json=valid_payload).json()
        assert body["scorer"] == "fallback" and body["model_version"] == "fallback-logreg"
    finally:
        svc.force_fallback = False


def test_both_models_down_served_by_heuristic(client, valid_payload):
    svc = STATE["service"]
    saved = (svc.primary, svc.fallback)
    svc.primary = svc.fallback = None
    try:
        r = client.post("/predict", json=valid_payload)
        assert r.status_code == 200 and r.json()["scorer"] == "heuristic"
        assert r.json()["model_version"] == "heuristic-rule"
        h = client.get("/health").json()
        assert h["status"] == "degraded" and h["heuristic_available"]
    finally:
        svc.primary, svc.fallback = saved


def test_unavailable_returns_503(client, valid_payload):
    svc = STATE["service"]
    saved = (svc.primary, svc.fallback, svc.rule)
    svc.primary = svc.fallback = svc.rule = None
    try:
        r = client.post("/predict", json=valid_payload)
        assert r.status_code == 503 and r.json()["error_code"] == "MODEL_UNAVAILABLE"
        assert client.get("/health").status_code == 503
    finally:
        svc.primary, svc.fallback, svc.rule = saved


def test_health_reports_resilience_config(client):
    h = client.get("/health").json()
    assert h["circuit_breaker"] == "closed"
    assert h["latency_budget_ms"] == float(CONTRACT_TEST_BUDGET_MS)  # taken from LATENCY_BUDGET_MS


def test_service_warmed_up_at_startup(client):
    assert client.get("/metrics").json()["warmup_ms"] > 0


def test_metrics_endpoint(client, valid_payload):
    client.post("/predict", json=valid_payload)
    m = client.get("/metrics").json()
    assert m["requests"] >= 1 and "latency_ms_p95" in m
