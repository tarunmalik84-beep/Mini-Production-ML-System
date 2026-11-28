"""Artifact loading + scoring with a graceful-degradation chain.

    ┌ circuit breaker CLOSED ┐
    primary LightGBM ──(error | slower than latency budget)──► LogReg fallback
                                                                  │ (error / missing)
                                                                  ▼
                                                  heuristic rule  "V14 <= cut"  (no model file)
                                                                  │ (error / disabled)
                                                                  ▼
                                                  ScoringUnavailable  → HTTP 503

* Latency budget: the primary model runs on a worker thread; if it has not
  answered within ``latency_budget_ms`` the request is answered by the next tier
  (the slow call finishes in the background and is discarded).
* Circuit breaker: after ``breaker_failures`` consecutive primary errors/timeouts
  the breaker OPENS and the primary is skipped entirely for ``breaker_cooldown_s``
  (no wasted work while it is sick); then one trial request (HALF_OPEN) decides
  whether it CLOSES again.
Shared by the REST API (serving/app.py) and the batch CLI (serving/predict_batch.py).
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import (
    BREAKER_COOLDOWN_S, BREAKER_FAILURES, FALLBACK_FILE, HEURISTIC_DEFAULT, METADATA_FILE,
    PCA_FEATURES, PIPELINE_FILE, RAW_INPUT_FEATURES,
)

log = logging.getLogger("model_service")

# Records with more imputed inputs than this are not auto-approved: the score
# would be mostly the imputer's opinion, so the transaction is routed to REVIEW.
MAX_IMPUTED_FEATURES = 5


class ScoringUnavailable(RuntimeError):
    """No scorer (primary, fallback or heuristic) could score the request."""


@dataclass
class ScoreResult:
    proba: np.ndarray
    flags: np.ndarray
    threshold: float
    scorer: str                       # "primary" | "fallback" | "heuristic"
    warnings: list[list[str]] = field(default_factory=list)


class CircuitBreaker:
    """Thread-safe CLOSED -> OPEN -> HALF_OPEN -> CLOSED breaker."""

    def __init__(self, failures: int, cooldown_s: float):
        self.max_failures, self.cooldown_s = failures, cooldown_s
        self.failures, self.opened_at, self.state = 0, 0.0, "closed"
        self.times_opened = 0
        self._lock = threading.Lock()

    def allow(self) -> bool:
        with self._lock:
            if self.state == "open" and time.monotonic() - self.opened_at >= self.cooldown_s:
                self.state = "half_open"          # let one trial request through
                return True
            return self.state != "open"

    def success(self) -> None:
        with self._lock:
            self.failures, self.state = 0, "closed"

    def failure(self) -> None:
        with self._lock:
            self.failures += 1
            if self.state == "half_open" or self.failures >= self.max_failures:
                if self.state != "open":
                    self.times_opened += 1
                    log.error("circuit breaker OPEN after %d failure(s)", self.failures)
                self.state, self.opened_at = "open", time.monotonic()


class ModelService:
    def __init__(self, pipeline_path: Path = PIPELINE_FILE, fallback_path: Path = FALLBACK_FILE,
                 metadata_path: Path = METADATA_FILE, n_threads: int = 1,
                 latency_budget_ms: float | None = None, breaker_failures: int = BREAKER_FAILURES,
                 breaker_cooldown_s: float = BREAKER_COOLDOWN_S):
        """n_threads: LightGBM threads per predict call (1 for the online API to avoid
        over-subscription; the batch CLI passes the CPU count).
        latency_budget_ms: None = no budget (batch); the API sets one."""
        self.primary = self.fallback = None
        self.metadata: dict = {}
        self.force_fallback = os.getenv("FORCE_FALLBACK", "0") == "1"    # ops kill-switch: skip primary
        self.force_heuristic = os.getenv("FORCE_HEURISTIC", "0") == "1"  # ops kill-switch: rule only
        self.latency_budget_ms = latency_budget_ms
        self.breaker = CircuitBreaker(breaker_failures, breaker_cooldown_s)
        self.counters = {"primary_errors": 0, "primary_timeouts": 0}
        self._pool = ThreadPoolExecutor(max_workers=64, thread_name_prefix="primary") if latency_budget_ms else None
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
        self.rule: dict | None = self.metadata.get("heuristic_rule") or dict(HEURISTIC_DEFAULT)
        self.model_version = self.metadata.get("model_version", "unknown")
        self._bounds = None
        if self.primary is not None:
            self.primary.named_steps["clf"].set_params(n_jobs=n_threads)
            fb = self.primary.named_steps["features"]
            self._bounds = (fb.v_lower_, fb.v_upper_, fb.amount_cap_)
        self.warmup_ms = self._warmup()

    # ------------------------------------------------------------------ warm-up
    def _warmup(self, rounds: int = 3) -> float:
        """Run a few dummy predictions before serving traffic.

        The very first predict is slow (lazy imports, LightGBM/OpenMP and thread
        initialisation, cold page cache: measured 25-1,047 ms vs ~4 ms warm). Without
        a warm-up the first real request would blow the latency budget and be
        served by the fallback. Warm-up calls bypass the budget and the breaker.
        """
        t0 = time.perf_counter()
        dummy = pd.DataFrame([[0.0] * len(RAW_INPUT_FEATURES)], columns=RAW_INPUT_FEATURES)
        for model in (self.primary, self.fallback):
            if model is None:
                continue
            try:
                for _ in range(rounds):
                    model.predict_proba(dummy)
                if model is self.primary and self._pool is not None:
                    # also spin up the worker thread(s) the budget path uses
                    for f in [self._pool.submit(model.predict_proba, dummy) for _ in range(2)]:
                        f.result()
            except Exception:
                log.exception("warm-up failed (scoring will still fall back if needed)")
        ms = (time.perf_counter() - t0) * 1000
        log.info("warm-up done in %.0f ms", ms)
        return ms

    # ------------------------------------------------------------------ status
    @property
    def status(self) -> str:
        if (self.primary is not None and not self.force_fallback and not self.force_heuristic
                and self.breaker.state != "open"):
            return "ok"
        if self.fallback is not None or self.rule is not None:
            return "degraded"
        return "unavailable"

    def scorers_available(self) -> dict:
        return {"primary": self.primary is not None and not (self.force_fallback or self.force_heuristic),
                "fallback": self.fallback is not None, "heuristic": self.rule is not None}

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

    def _primary_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self._pool is None:
            return self.primary.predict_proba(X)[:, 1]
        fut = self._pool.submit(self.primary.predict_proba, X)
        return fut.result(timeout=self.latency_budget_ms / 1000.0)[:, 1]

    def _heuristic(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        r = self.rule
        x = X[r["feature"]].to_numpy(dtype=float)
        flags = np.isnan(x) | (x <= r["cut"])           # missing key feature -> conservative REVIEW
        proba = np.where(flags, r["p_flagged"], r["p_unflagged"])
        return proba, flags

    # ------------------------------------------------------------------ scoring
    def score(self, df: pd.DataFrame) -> ScoreResult:
        """Vectorised scoring of a frame with RAW_INPUT_FEATURES columns."""
        X = df[RAW_INPUT_FEATURES].astype("float64")
        warnings = self._row_warnings(X)
        low_conf = X.isna().sum(axis=1).to_numpy() > MAX_IMPUTED_FEATURES
        for i in np.flatnonzero(low_conf):
            warnings[i].append("low_confidence:too_many_missing->REVIEW")

        def tag(msg):
            for w in warnings:
                w.append(msg)

        if self.force_heuristic:
            tag("degraded:forced_heuristic")
        elif self.primary is not None and not self.force_fallback:
            if self.breaker.allow():
                try:
                    p = self._primary_proba(X)
                    self.breaker.success()
                    return ScoreResult(p, (p >= self.threshold) | low_conf, self.threshold, "primary", warnings)
                except FutureTimeout:
                    self.counters["primary_timeouts"] += 1; self.breaker.failure()
                    log.warning("primary exceeded latency budget (%.0f ms); degrading", self.latency_budget_ms)
                    tag(f"degraded:primary_timeout>{self.latency_budget_ms:.0f}ms")
                except Exception:
                    self.counters["primary_errors"] += 1; self.breaker.failure()
                    log.exception("primary model failed; degrading")
                    tag("degraded:primary_error")
            else:
                tag("degraded:circuit_open")
        if self.fallback is not None and not self.force_heuristic:
            try:
                p = self.fallback.predict_proba(X)[:, 1]
                return ScoreResult(p, (p >= self.fallback_threshold) | low_conf, self.fallback_threshold,
                                   "fallback", warnings)
            except Exception:
                log.exception("fallback model failed; using heuristic rule")
                tag("degraded:fallback_error")
        if self.rule is not None:
            try:
                p, f = self._heuristic(X)
                return ScoreResult(p, f | low_conf, float(self.rule["cut"]), "heuristic", warnings)
            except Exception:
                log.exception("heuristic rule failed")
        raise ScoringUnavailable("no scorer available (primary, fallback and heuristic all failed)")
