"""Pydantic v2 request/response contracts for the fraud-scoring API.

Design choices
* ``extra="forbid"`` — unknown fields are rejected (typos such as ``ammount``
  never silently become a missing value).
* ``Amount`` and ``Time`` are required and range-checked; V1..V28 are nullable
  floats (an upstream PCA feature can be unavailable) — nulls are imputed with
  the train median inside the pipeline and reported back in ``warnings``.
* NaN/Infinity are rejected (``allow_inf_nan=False``).
"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, create_model

from src.config import PCA_FEATURES

MAX_BATCH = 1000


class _TransactionBase(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False,
                              json_schema_extra={"example": {
                                  "transaction_id": "txn-000123", "Time": 40000.0, "Amount": 149.62,
                                  **{f: 0.0 for f in PCA_FEATURES}}})

    transaction_id: Optional[str] = Field(default=None, max_length=64,
                                          description="Caller's id, echoed back")
    Time: float = Field(..., ge=0, le=1e9, description="Seconds since reference start")
    Amount: float = Field(..., ge=0, le=1_000_000, description="Transaction amount (EUR)")


# V1..V28: generated to avoid 28 hand-written, error-prone declarations.
TransactionIn = create_model(
    "TransactionIn", __base__=_TransactionBase,
    **{f: (Optional[float], Field(..., ge=-1_000, le=1_000, description=f"PCA component {f}"))
       for f in PCA_FEATURES},
)


class BatchIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    transactions: list[TransactionIn] = Field(..., min_length=1, max_length=MAX_BATCH)  # type: ignore[valid-type]


class PredictionOut(BaseModel):
    transaction_id: Optional[str]
    fraud_probability: float = Field(..., ge=0, le=1)
    is_fraud: bool
    decision: Literal["APPROVE", "REVIEW"]
    threshold: float
    model_version: str
    scorer: Literal["primary", "fallback", "heuristic"]
    warnings: list[str] = []


class BatchOut(BaseModel):
    predictions: list[PredictionOut]
    n: int
    latency_ms: float


class ErrorOut(BaseModel):
    error_code: str
    message: str
    request_id: Optional[str] = None
    details: Optional[list] = None


class HealthOut(BaseModel):
    status: Literal["ok", "degraded", "unavailable"]
    primary_loaded: bool
    fallback_loaded: bool
    heuristic_available: bool
    circuit_breaker: Literal["closed", "open", "half_open"]
    latency_budget_ms: Optional[float]
    model_version: Optional[str]
