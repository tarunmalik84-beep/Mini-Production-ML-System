"""Edge-case robustness matrix: fires crafted payloads at the API (in-process
TestClient, real artifacts) and records status code, scorer and warnings.

Usage:
    python -m serving.robustness      # -> reports/robustness.csv
"""
from __future__ import annotations

import copy

import pandas as pd
from fastapi.testclient import TestClient

from serving.app import STATE, app
from src.config import PCA_FEATURES, RAW_INPUT_FEATURES, REPORT_DIR, ROOT


def main() -> None:
    base = pd.read_csv(ROOT / "data" / "sample_unseen.csv").iloc[0][["transaction_id", *RAW_INPUT_FEATURES]].to_dict()

    def v(**kw):
        p = copy.deepcopy(base); p.update(kw); return p

    def drop(*ks):
        p = copy.deepcopy(base)
        for k in ks: p.pop(k)
        return p

    cases = [
        ("Valid transaction", v()),
        ("Null PCA feature (V14=null)", v(V14=None)),
        ("All 28 PCA features null", v(**{f: None for f in PCA_FEATURES})),
        ("Extreme outlier V10=999", v(V10=999.0)),
        ("Huge amount 900,000", v(Amount=900_000.0)),
        ("Zero amount", v(Amount=0.0)),
        ("Numeric string Amount='12.5' (lax coercion)", v(Amount="12.5")),
        ("Missing required Amount", drop("Amount")),
        ("Negative Amount", v(Amount=-3.0)),
        ("Non-numeric V1='abc'", v(V1="abc")),
        ("Unknown extra field", v(ammount=10)),
        ("Out-of-range V2=1e6", v(V2=1e6)),
        ("Empty JSON object", {}),
    ]
    rows = []
    with TestClient(app) as c:
        for name, payload in cases:
            r = c.post("/predict", json=payload); b = r.json()
            rows.append({"case": name, "status": r.status_code,
                         "outcome": b.get("decision") or b.get("error_code"),
                         "fraud_probability": b.get("fraud_probability"),
                         "warnings": ";".join(b.get("warnings", [])) or ""})
        r = c.post("/predict", content=b"{not json", headers={"content-type": "application/json"})
        rows.append({"case": "Malformed JSON body", "status": r.status_code, "outcome": r.json().get("error_code"),
                     "fraud_probability": None, "warnings": ""})
        svc = STATE["service"]; svc.force_fallback = True
        b = c.post("/predict", json=v()).json()
        rows.append({"case": "Primary model disabled (degraded)", "status": 200, "outcome": b["decision"],
                     "fraud_probability": b["fraud_probability"], "warnings": f"scorer={b['scorer']}"})
        saved = svc.fallback; svc.fallback = None
        r = c.post("/predict", json=v())
        rows.append({"case": "No model available", "status": r.status_code, "outcome": r.json()["error_code"],
                     "fraud_probability": None, "warnings": ""})
        svc.fallback = saved; svc.force_fallback = False
    df = pd.DataFrame(rows)
    df.to_csv(REPORT_DIR / "robustness.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
