"""FastAPI online-scoring service.

Run:
    uvicorn serving.app:app --host 0.0.0.0 --port 8000

Endpoints
    GET  /health          liveness + which models are loaded (200 / 503)
    GET  /metadata        model version, threshold, training lineage
    GET  /metrics         in-process request counters and latency percentiles
    POST /predict         score one transaction
    POST /predict/batch   score up to 1000 transactions in one vectorised call

Error contract (JSON body = ErrorOut):
    422 INVALID_PAYLOAD      schema validation failed (missing / extra / out-of-range field)
    503 MODEL_UNAVAILABLE    no scorer (primary, fallback, heuristic) can score

Resilience (env vars): LATENCY_BUDGET_MS (default 50), BREAKER_FAILURES (5),
BREAKER_COOLDOWN_S (30), FORCE_FALLBACK=1 (kill-switch). See serving/model_service.py.
    500 INTERNAL_ERROR       anything unexpected (logged with request id)
"""
from __future__ import annotations

import json
import logging
import os
import time
import uuid
from collections import deque
from contextlib import asynccontextmanager

import numpy as np
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from serving.model_service import ModelService, ScoringUnavailable
from serving.schemas import BatchIn, BatchOut, ErrorOut, HealthOut, PredictionOut, TransactionIn
from src.config import BREAKER_COOLDOWN_S, BREAKER_FAILURES, LATENCY_BUDGET_MS, RAW_INPUT_FEATURES

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("fraud_api")

STATE: dict = {"service": None, "latencies": deque(maxlen=10_000),
               "counts": {"requests": 0, "errors_4xx": 0, "errors_5xx": 0, "fallback": 0, "heuristic": 0, "flagged": 0}}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Artifacts are loaded once at start-up, never per request.
    budget = float(os.getenv("LATENCY_BUDGET_MS", LATENCY_BUDGET_MS))
    STATE["service"] = ModelService(
        latency_budget_ms=budget if budget > 0 else None,
        breaker_failures=int(os.getenv("BREAKER_FAILURES", BREAKER_FAILURES)),
        breaker_cooldown_s=float(os.getenv("BREAKER_COOLDOWN_S", BREAKER_COOLDOWN_S)))
    log.info(json.dumps({"event": "startup", "status": STATE["service"].status,
                         "model_version": STATE["service"].model_version}))
    yield


app = FastAPI(title="Fraud Scoring API", version="1.0.0", lifespan=lifespan,
              description="Real-time credit-card fraud scoring (LightGBM, cost-tuned threshold).")


def svc() -> ModelService:
    return STATE["service"]


# ---------------------------------------------------------------- middleware / errors
@app.middleware("http")
async def access_log(request: Request, call_next):
    rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
    request.state.request_id = rid
    t0 = time.perf_counter()
    response = await call_next(request)
    ms = (time.perf_counter() - t0) * 1000
    response.headers["X-Request-ID"] = rid
    response.headers["X-Process-Time-ms"] = f"{ms:.3f}"
    if request.url.path.startswith("/predict"):
        c = STATE["counts"]; c["requests"] += 1
        if 400 <= response.status_code < 500: c["errors_4xx"] += 1
        elif response.status_code >= 500: c["errors_5xx"] += 1
        else: STATE["latencies"].append(ms)
        log.info(json.dumps({"event": "request", "rid": rid, "path": request.url.path,
                             "status": response.status_code, "ms": round(ms, 3)}))
    return response


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    details = [{"loc": list(e["loc"]), "msg": e["msg"], "type": e["type"]} for e in exc.errors()]
    body = ErrorOut(error_code="INVALID_PAYLOAD", message="request failed schema validation",
                    request_id=getattr(request.state, "request_id", None), details=details)
    return JSONResponse(status_code=422, content=body.model_dump())


@app.exception_handler(ScoringUnavailable)
async def unavailable_handler(request: Request, exc: ScoringUnavailable):
    body = ErrorOut(error_code="MODEL_UNAVAILABLE", message=str(exc),
                    request_id=getattr(request.state, "request_id", None))
    return JSONResponse(status_code=503, content=body.model_dump())


@app.exception_handler(Exception)
async def internal_handler(request: Request, exc: Exception):
    log.exception("unhandled error")
    body = ErrorOut(error_code="INTERNAL_ERROR", message="unexpected server error",
                    request_id=getattr(request.state, "request_id", None))
    return JSONResponse(status_code=500, content=body.model_dump())


# ---------------------------------------------------------------- scoring core
def _score(records: list) -> list[PredictionOut]:
    s = svc()
    df = pd.DataFrame([r.model_dump() for r in records])
    ids = df.pop("transaction_id").tolist()
    res = s.score(df[RAW_INPUT_FEATURES])
    if res.scorer != "primary":
        STATE["counts"][res.scorer] += len(records)
    STATE["counts"]["flagged"] += int(res.flags.sum())
    version = {"primary": s.model_version, "fallback": "fallback-logreg", "heuristic": "heuristic-rule"}[res.scorer]
    return [PredictionOut(transaction_id=i, fraud_probability=round(float(p), 6), is_fraud=bool(f),
                          decision="REVIEW" if f else "APPROVE", threshold=res.threshold,
                          model_version=version, scorer=res.scorer, warnings=w)
            for i, p, f, w in zip(ids, res.proba, res.flags, res.warnings)]


# ---------------------------------------------------------------- endpoints
@app.get("/health", response_model=HealthOut, responses={503: {"model": HealthOut}})
def health():
    s = svc()
    body = HealthOut(status=s.status, primary_loaded=s.primary is not None,
                     fallback_loaded=s.fallback is not None, heuristic_available=s.rule is not None,
                     circuit_breaker=s.breaker.state, latency_budget_ms=s.latency_budget_ms,
                     model_version=s.model_version)
    return JSONResponse(status_code=503 if s.status == "unavailable" else 200, content=body.model_dump())


@app.get("/metadata")
def metadata():
    m = svc().metadata
    keys = ("model_name", "model_version", "trained_at_utc", "decision_threshold", "fallback_threshold", "heuristic_rule",
            "cost_model", "hyperparameters", "validation", "input_features", "env")
    return {k: m.get(k) for k in keys}


@app.get("/metrics")
def metrics():
    lat = np.array(STATE["latencies"]) if STATE["latencies"] else np.array([np.nan])
    s = svc()
    return {**STATE["counts"], **s.counters, "circuit_breaker": s.breaker.state,
            "breaker_times_opened": s.breaker.times_opened, "warmup_ms": round(s.warmup_ms, 1), "latency_ms_p50": float(np.nanpercentile(lat, 50)),
            "latency_ms_p95": float(np.nanpercentile(lat, 95)),
            "latency_ms_p99": float(np.nanpercentile(lat, 99)), "window": int(len(STATE["latencies"]))}


@app.post("/predict", response_model=PredictionOut,
          responses={422: {"model": ErrorOut}, 503: {"model": ErrorOut}})
def predict(txn: TransactionIn):  # type: ignore[valid-type]
    return _score([txn])[0]


@app.post("/predict/batch", response_model=BatchOut,
          responses={422: {"model": ErrorOut}, 503: {"model": ErrorOut}})
def predict_batch(batch: BatchIn):
    t0 = time.perf_counter()
    preds = _score(batch.transactions)
    return BatchOut(predictions=preds, n=len(preds), latency_ms=round((time.perf_counter() - t0) * 1000, 3))
