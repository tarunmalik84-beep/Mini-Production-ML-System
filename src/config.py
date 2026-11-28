"""Central configuration: paths, constants and business-cost assumptions.

Every script imports from here so that training, serving, benchmarking and
monitoring all agree on file locations, feature order and the decision policy.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
ARTIFACT_DIR = ROOT / "artifacts"
REPORT_DIR = ROOT / "reports"
FIG_DIR = REPORT_DIR / "figures"

RAW_CSV = DATA_DIR / "creditcard.csv"
DATA_URL = (
    "https://raw.githubusercontent.com/nsethi31/"
    "Kaggle-Data-Credit-Card-Fraud-Detection/master/creditcard.csv"
)
# SHA-256 of the exact file used for every number in the report.
DATA_SHA256 = "33a178be65174943a07d1736acf5898f6c8e1fa80950dbbe598c17eda968ec59"

TARGET = "Class"
TIME_COL = "Time"
PCA_FEATURES = [f"V{i}" for i in range(1, 29)]
RAW_INPUT_FEATURES = [TIME_COL, *PCA_FEATURES, "Amount"]  # what a client sends
MODEL_FEATURES = [*PCA_FEATURES, "log_amount", "hour_sin", "hour_cos"]  # what the model sees

# Temporal split: fractions of the (time-sorted) timeline.
TRAIN_FRAC = 0.60
VAL_FRAC = 0.20  # remainder (0.20) is the held-out test window

RANDOM_STATE = 42

# Business cost model (EUR, the dataset is from European card holders).
# A missed fraud (FN) costs the transaction amount (charge-back) plus handling;
# a false alarm (FP) costs an analyst review / customer-friction cost.
FN_FIXED_COST = 15.0   # charge-back handling fee per missed fraud
FP_COST = 5.0          # manual review + customer friction per false alarm

# Artifact file names
PIPELINE_FILE = ARTIFACT_DIR / "fraud_pipeline.joblib"
FALLBACK_FILE = ARTIFACT_DIR / "fallback_logreg.joblib"
METADATA_FILE = ARTIFACT_DIR / "model_metadata.json"
REFERENCE_FILE = ARTIFACT_DIR / "drift_reference.json"

# Serving resilience defaults (overridable by env vars in serving/app.py)
LATENCY_BUDGET_MS = 50.0        # primary model must answer within this, else fallback
BREAKER_FAILURES = 5            # consecutive primary failures/timeouts that open the breaker
BREAKER_COOLDOWN_S = 30.0       # how long the breaker stays open before a trial request
# Last-resort rule used only if model_metadata.json is unreadable; the trained values
# (learned on train, tuned on validation) live in metadata["heuristic_rule"].
HEURISTIC_DEFAULT = {"feature": "V14", "cut": -4.28, "p_flagged": 0.5, "p_unflagged": 0.0006}
