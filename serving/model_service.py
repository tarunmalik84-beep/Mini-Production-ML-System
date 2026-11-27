"""Artifact loading + scoring with a graceful-degradation chain.

    primary LightGBM pipeline  --(exception)-->  logistic-regression fallback
                               --(exception)-->  ScoringUnavailable (API returns 503)

Shared by the REST API (serving/app.py) and the batch CLI (serving/predict_batch.py)
so the two paths cannot diverge.
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import FALLBACK_FILE, METADATA_FILE, PCA_FEATURES, PIPELINE_FILE, RAW_INPUT_FEATURES

log = logging.getLogger("model_service")

# Records with more imputed inputs than this are not auto-approved: the score
# would be mostly the imputer's opinion, so the transaction is routed to REVIEW.
MAX_IMPUTED_FEATURES = 5


class ScoringUnavailable(RuntimeError):
    """Neither the primary nor the fallback model could score the request."""


@dataclass
class ScoreResult:
    proba: np.ndarray
    flags: np.ndarray
    threshold: float
    scorer: str
    warnings: list[list[str]] = field(default_factory=list)


class ModelService:
    def __init__(self, pipeline_path: Path = PIPELINE_FILE, fallback_path: Path = FALLBACK_FILE,
                 metadata_path: Path = METADATA_FILE, n_threads: int = 1):
        """n_threads: LightGBM threads per predict call. 1 for the online API
        (avoids thread over-subscription under concurrent requests); the batch
        CLI passes the CPU count for vectorised throughput."""
        self.primary = self.fallback = None
        self.metadata: dict = {}
        self.force_fallback = os.getenv("FORCE_FALLBACK", "0") == "1"  # ops kill-switch
        try:
            self.metadata = json.loads(Path(metadata_path).read_text())
        except Exception:
            log.exception("metadata could not be loaded from %s", metadata_path)
        for attr, path in (("primary", pipeline_path), ("fallback", fallback_path)):
            try:
                setattr(self, attr, joblib.load(path))
                log.info("loaded %s model from %s", attr, path)
            except Exception:
                log.exception("failed to load %s model from %s", attr, path)
        # Artifact contract check: the serialized pipeline must expect exactly the
        # inputs this code version sends; otherwise refuse to serve it (fallback).
        expected = self.metadata.get("input_features")
        if self.primary is not None and expected != RAW_INPUT_FEATURES:
            log.error("artifact contract mismatch: metadata input_features=%s, code expects %s; "
                      "primary model disabled", expected, RAW_INPUT_FEATURES)
            self.primary = None
        self.threshold = float(self.metadata.get("decision_threshold", 0.5))
        self.fallback_threshold = float(self.metadata.get("fallback_threshold", 0.5))
        self.model_version = self.metadata.get("model_version", "unknown")
        self._bounds = None
        if self.primary is not None:
            self.primary.named_steps["clf"].set_params(n_jobs=n_threads)
            fb = self.primary.named_steps["features"]
            self._bounds = (fb.v_lower_, fb.v_upper_, fb.amount_cap_)

    # ------------------------------------------------------------------ status
    @property
    def status(self) -> str:
        if self.primary is not None and not self.force_fallback:
            return "ok"
        return "degraded" if self.fallback is not None else "unavailable"

    # ------------------------------------------------------------------ helpers
    def _row_warnings(self, df: pd.DataFrame) -> list[list[str]]:
        """Data-quality notes per record: imputed nulls and clipped outliers."""
        out: list[list[str]] = [[] for _ in range(len(df))]
        raw = df[RAW_INPUT_FEATURES].to_numpy(dtype=np.float64)
        nulls = np.isnan(raw)
        names = np.array(RAW_INPUT_FEATURES)
        for i in np.flatnonzero(nulls.any(axis=1)):
            out[i].append("imputed:" + ",".join(names[nulls[i]]))
        if self._bounds is not None:
            lo, hi, cap = self._bounds
            v = raw[:, 1:29]  # V1..V28 in RAW_INPUT_FEATURES order
            with np.errstate(invalid="ignore"):
                clipped = (v < lo) | (v > hi)
                big_amount = raw[:, 29] > cap
            for i in np.flatnonzero(clipped.any(axis=1)):
                out[i].append("clipped_outlier:" + ",".join(np.array(PCA_FEATURES)[clipped[i]]))
            for i in np.flatnonzero(big_amount):
                out[i].append("clipped_outlier:Amount")
        return out

    def score(self, df: pd.DataFrame) -> ScoreResult:
        """Vectorised scoring of a frame with RAW_INPUT_FEATURES columns."""
        X = df[RAW_INPUT_FEATURES].astype("float64")
        warnings = self._row_warnings(X)
        low_conf = X.isna().sum(axis=1).to_numpy() > MAX_IMPUTED_FEATURES
        for i in np.flatnonzero(low_conf):
            warnings[i].append("low_confidence:too_many_missing->REVIEW")
        if self.primary is not None and not self.force_fallback:
            try:
                p = self.primary.predict_proba(X)[:, 1]
                return ScoreResult(p, (p >= self.threshold) | low_conf, self.threshold, "primary", warnings)
            except Exception:
                log.exception("primary model failed; falling back")
        if self.fallback is not None:
            try:
                p = self.fallback.predict_proba(X)[:, 1]
                return ScoreResult(p, (p >= self.fallback_threshold) | low_conf, self.fallback_threshold,
                                   "fallback", warnings)
            except Exception:
                log.exception("fallback model failed")
        raise ScoringUnavailable("no model available to score the request")
