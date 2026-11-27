import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import PCA_FEATURES  # noqa: E402


@pytest.fixture(scope="session")
def sample_df() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data" / "sample_unseen.csv")


@pytest.fixture()
def valid_payload() -> dict:
    return {"transaction_id": "t-1", "Time": 40_000.0, "Amount": 120.5, **{f: 0.1 for f in PCA_FEATURES}}


@pytest.fixture()
def client():
    from fastapi.testclient import TestClient
    from serving.app import app
    with TestClient(app) as c:  # context manager runs the lifespan (artifact loading)
        yield c
