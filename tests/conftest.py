import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import PCA_FEATURES  # noqa: E402


@pytest.fixture(autouse=True)
def _standard_serving_config(monkeypatch):
    """Tests define their own config; ignore ops overrides left in the shell/notebook."""
    for k in ("LATENCY_BUDGET_MS", "FORCE_FALLBACK", "FORCE_HEURISTIC", "BREAKER_FAILURES", "BREAKER_COOLDOWN_S"):
        monkeypatch.delenv(k, raising=False)


@pytest.fixture(scope="session")
def sample_df() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data" / "sample_unseen.csv")


@pytest.fixture()
def valid_payload() -> dict:
    return {"transaction_id": "t-1", "Time": 40_000.0, "Amount": 120.5, **{f: 0.1 for f in PCA_FEATURES}}


# API *contract* tests must not depend on how fast the host is (shared CI / Colab
# CPUs can stall for tens of ms). They run with a generous budget; the latency-budget
# behaviour itself is tested deterministically in test_inference.py (injected 300 ms delay).
CONTRACT_TEST_BUDGET_MS = "1000"


@pytest.fixture()
def client(monkeypatch):
    from fastapi.testclient import TestClient
    from serving.app import app
    monkeypatch.setenv("LATENCY_BUDGET_MS", CONTRACT_TEST_BUDGET_MS)
    with TestClient(app) as c:  # context manager runs the lifespan (artifact loading)
        yield c
