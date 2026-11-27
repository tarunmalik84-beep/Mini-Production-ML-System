import numpy as np
import pandas as pd

from monitoring.drift import build_reference, drift_report, psi
from src.config import RAW_INPUT_FEATURES


def _window(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.normal(size=(n, len(RAW_INPUT_FEATURES))), columns=RAW_INPUT_FEATURES)
    df["Amount"] = rng.lognormal(3, 1, n)
    df["Time"] = rng.uniform(0, 86_400, n)
    return df


def test_psi_zero_for_identical_distribution():
    p = np.full(10, 0.1)
    assert psi(p, p) == 0.0


def test_no_alert_on_same_distribution():
    ref = build_reference(_window(seed=1))
    rep = drift_report(_window(seed=2), ref)
    assert (rep.status == "ALERT").sum() == 0


def test_shift_triggers_alert_on_that_feature():
    ref = build_reference(_window(seed=1))
    w = _window(seed=2); w["V14"] += 1.0
    rep = drift_report(w, ref).set_index("feature")
    assert rep.loc["V14", "status"] == "ALERT"
    assert rep.drop(index="V14").status.eq("ALERT").sum() == 0


def test_null_outage_triggers_null_rate_alert():
    ref = build_reference(_window(seed=1))
    w = _window(seed=2); w.loc[w.sample(frac=0.1, random_state=0).index, "V3"] = np.nan
    rep = drift_report(w, ref).set_index("feature")
    assert rep.loc["V3", "status"] == "ALERT" and rep.loc["V3", "reason"] == "null_rate"


def test_score_drift_reported():
    ref = build_reference(_window(seed=1), scores=np.random.default_rng(0).beta(1, 200, 4000))
    rep = drift_report(_window(seed=2), ref, scores=np.random.default_rng(1).beta(1, 20, 4000))
    assert rep.set_index("feature").loc["__score__", "status"] == "ALERT"
