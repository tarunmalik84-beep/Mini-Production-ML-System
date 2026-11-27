"""Inference integrity: artifacts load, outputs are sane, deterministic and robust."""
import json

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


def test_unavailable_when_no_model(sample_df):
    s = ModelService()
    s.primary = s.fallback = None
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
