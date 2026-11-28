"""Inference integrity: artifacts load, outputs are sane, deterministic and robust."""
import json
import time

import numpy as np
import pandas as pd
import pytest

from serving.model_service import ModelService, ScoringUnavailable
from serving.predict_batch import score_frame
from src.config import METADATA_FILE, MODEL_FEATURES, RAW_INPUT_FEATURES


@pytest.fixture(scope="module")
def service():
    return ModelService()


def test_artifacts_and_metadata_consistent(service):
    meta = json.loads(METADATA_FILE.read_text())
    assert service.primary is not None and service.fallback is not None
    assert meta["input_features"] == RAW_INPUT_FEATURES
    assert meta["model_features"] == MODEL_FEATURES
    assert 0 < meta["decision_threshold"] < 1
    assert list(service.primary.named_steps["features"].get_feature_names_out()) == MODEL_FEATURES


def test_scores_are_probabilities_and_deterministic(service, sample_df):
    a = service.score(sample_df[RAW_INPUT_FEATURES]).proba
    b = service.score(sample_df[RAW_INPUT_FEATURES]).proba
    assert a.shape == (len(sample_df),)
    assert np.all((a >= 0) & (a <= 1)) and np.array_equal(a, b)


def test_single_row_equals_batch_row(service, sample_df):
    batch = service.score(sample_df[RAW_INPUT_FEATURES]).proba
    one = service.score(sample_df[RAW_INPUT_FEATURES].iloc[[17]]).proba
    assert one[0] == pytest.approx(batch[17], abs=1e-12)


def test_column_order_does_not_matter(service, sample_df):
    X = sample_df[RAW_INPUT_FEATURES]
    shuffled = X[list(reversed(RAW_INPUT_FEATURES))]
    assert np.allclose(service.score(X).proba, service.score(shuffled).proba)


def test_missing_values_are_imputed_and_flagged(service, sample_df):
    X = sample_df[RAW_INPUT_FEATURES].head(5).copy()
    X.loc[X.index[0], ["V1", "V14"]] = np.nan
    res = service.score(X)
    assert np.isfinite(res.proba).all()
    assert any(w.startswith("imputed:V1,V14") for w in res.warnings[0])
    assert res.warnings[1] == []


def test_extreme_outliers_are_clipped_not_crashing(service, sample_df):
    X = sample_df[RAW_INPUT_FEATURES].head(3).copy()
    X.loc[X.index[0], "V10"] = 999.0
    X.loc[X.index[1], "Amount"] = 900_000.0
    res = service.score(X)
    assert np.isfinite(res.proba).all()
    assert "clipped_outlier:V10" in res.warnings[0][0]
    assert "clipped_outlier:Amount" in res.warnings[1]


def test_fallback_used_when_primary_fails(sample_df):
    s = ModelService()

    class Broken:
        def predict_proba(self, X):
            raise RuntimeError("boom")

    s.primary = Broken()
    res = s.score(sample_df[RAW_INPUT_FEATURES].head(10))
    assert res.scorer == "fallback" and len(res.proba) == 10


def test_heuristic_when_no_model(sample_df):
    s = ModelService()
    s.primary = s.fallback = None
    X = sample_df[RAW_INPUT_FEATURES].head(50).copy()
    X.loc[X.index[0], "V14"] = -10.0       # clearly beyond the learned cut
    X.loc[X.index[1], "V14"] = np.nan      # key feature missing -> conservative REVIEW
    res = s.score(X)
    assert res.scorer == "heuristic"
    assert bool(res.flags[0]) and bool(res.flags[1])
    assert res.flags[2:].mean() < 0.2


def test_unavailable_when_no_scorer(sample_df):
    s = ModelService()
    s.primary = s.fallback = s.rule = None
    with pytest.raises(ScoringUnavailable):
        s.score(sample_df[RAW_INPUT_FEATURES].head(1))


def test_batch_cli_frame_keeps_ids_and_coerces_bad_values(service, sample_df):
    df = sample_df.head(4).copy()
    df["V5"] = df["V5"].astype(object)
    df.loc[df.index[2], "V5"] = "not-a-number"
    out = score_frame(service, df, "transaction_id")
    assert list(out.record_id) == list(df.transaction_id)
    assert "imputed:V5" in out.warnings.iloc[2]
    assert set(out.decision) <= {"APPROVE", "REVIEW"}


def test_heavily_imputed_record_is_routed_to_review(service, sample_df):
    X = sample_df[RAW_INPUT_FEATURES].head(2).copy()
    X.loc[X.index[0], [f"V{i}" for i in range(1, 29)]] = np.nan
    res = service.score(X)
    assert bool(res.flags[0]) and any(w.startswith("low_confidence") for w in res.warnings[0])
    assert not res.flags[1]


def test_contract_mismatch_disables_primary(tmp_path):
    meta = json.loads(METADATA_FILE.read_text())
    meta["input_features"] = ["Time", "Amount"]  # artifact built for a different schema
    bad = tmp_path / "meta.json"; bad.write_text(json.dumps(meta))
    s = ModelService(metadata_path=bad)
    assert s.primary is None and s.status == "degraded"


class _Slow:
    """Wraps the real model but sleeps first, simulating a degraded primary."""
    def __init__(self, inner, delay):
        self.inner, self.delay, self.calls = inner, delay, 0
        self.named_steps = inner.named_steps

    def predict_proba(self, X):
        self.calls += 1
        time.sleep(self.delay)
        return self.inner.predict_proba(X)


def test_latency_budget_falls_back_fast(sample_df):
    s = ModelService(latency_budget_ms=50)
    s.primary = _Slow(s.primary, 0.3)
    t0 = time.perf_counter()
    res = s.score(sample_df[RAW_INPUT_FEATURES].head(1))
    elapsed = time.perf_counter() - t0
    assert res.scorer == "fallback" and elapsed < 0.2
    assert any(w.startswith("degraded:primary_timeout") for w in res.warnings[0])
    assert s.counters["primary_timeouts"] == 1


def test_fast_primary_within_budget(sample_df):
    s = ModelService(latency_budget_ms=50)
    assert s.score(sample_df[RAW_INPUT_FEATURES].head(1)).scorer == "primary"


def test_circuit_breaker_opens_and_recovers(sample_df):
    s = ModelService(latency_budget_ms=50, breaker_failures=3, breaker_cooldown_s=0.3)
    real = s.primary
    slow = _Slow(real, 0.2)
    s.primary = slow
    X = sample_df[RAW_INPUT_FEATURES].head(1)
    for _ in range(3):
        s.score(X)
    assert s.breaker.state == "open" and s.status == "degraded"
    calls = slow.calls
    res = s.score(X)                                   # open: primary not even called
    assert res.scorer == "fallback" and slow.calls == calls
    assert any(w == "degraded:circuit_open" for w in res.warnings[0])
    s.primary = real                                    # primary healthy again
    time.sleep(0.35)                                    # cooldown elapsed -> half-open trial
    assert s.score(X).scorer == "primary" and s.breaker.state == "closed"


def test_first_request_after_startup_is_fast_enough(sample_df):
    """Regression test for the cold-start bug seen on Colab: without warm-up the first
    call took 25-1,047 ms and fell back. After warm-up it must be served by the primary."""
    s = ModelService(latency_budget_ms=50)
    assert s.warmup_ms > 0
    assert s.score(sample_df[RAW_INPUT_FEATURES].head(1)).scorer == "primary"
