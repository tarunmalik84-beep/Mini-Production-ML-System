# Mini Production ML System — Real-Time Card Fraud Scoring

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tarunmalik84-beep/mini-production-ml-system/blob/main/notebooks/MLME_Fraud_System_Colab.ipynb) ![CI](https://github.com/tarunmalik84-beep/mini-production-ml-system/actions/workflows/ci.yml/badge.svg)

End-to-end production ML system for **credit-card fraud detection** (BITS Pilani WILP · ML Model
Engineering, Option B): leak-free temporal splitting, cost-sensitive LightGBM, serialized
artifacts, a FastAPI scoring service with schema validation and a fallback model, a batch
CLI, empirical latency/throughput profiling, and PSI/KS drift monitoring.

| | Held-out test window (last 7.7 h, 56,746 txns, 74 frauds) |
|---|---|
| **PR-AUC** | **0.793** (95% CI 0.705–0.874) vs 0.748 logistic baseline, 0.0013 dummy |
| Precision / recall @ cost-optimal threshold 0.64 | 0.857 / 0.730 (54 of 74 frauds caught, 9 false alarms) |
| Expected cost | **€3,067** vs €3,436 baseline vs €8,838 with no model |
| API latency, 1 client (p50 / p95 / p99) | **5.7 / 7.4 / 8.3 ms** |
| End-to-end validation | **10/10 steps, 83/83 checks pass** ([report](reports/VALIDATION_REPORT.md)) |
| Batch throughput | ~75,000 records/s |
| Slow-model fault (+200 ms) | p99 208 ms → **57 ms** with 50 ms budget; p50 3.1 ms once the circuit breaker opens |

![architecture](docs/architecture.png)

---

## 1. Quick start

Tested on CPython 3.13 (Linux); requires Python ≥ 3.11.

```bash
git clone https://github.com/tarunmalik84-beep/mini-production-ml-system.git
cd mini-production-ml-system
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt                          # exact env: pip install -r requirements.lock

python -m pytest -q                                      # 46 tests, no dataset download needed
uvicorn serving.app:app --port 8000                      # serve the committed artifacts
```

The trained artifacts are committed in `artifacts/`, so the API, batch CLI, tests and
benchmarks run straight after cloning. To reproduce training from scratch:

```bash
make train        # downloads + SHA-256-verifies the dataset, splits, trains, exports artifacts
make evaluate     # held-out test metrics + figures in reports/ (+ python -m src.anomaly)
make benchmark    # latency percentiles + throughput -> reports/benchmark.json
make robustness   # edge-case matrix -> reports/robustness.csv
make drift        # drift scenarios -> reports/drift_scenarios.csv
```
(Without `make`, run the module shown in the `Makefile`, e.g. `python -m src.train`.)

**Validate everything with one command.** This runs all 10 steps (S0–S9) as fresh subprocesses and asserts 83 checks:
```bash
python -m scripts.validate_system            # or --quick for a shorter benchmark
# -> reports/VALIDATION_REPORT.md  (PASS/FAIL per step and check)
```

**Step-by-step documentation:** [`docs/EXECUTION_GUIDE.md`](docs/EXECUTION_GUIDE.md) explains every step (why, how, input
parameters, outputs, impact) and how to run it locally, on GitHub and in Google Colab.
**Colab:** [`notebooks/MLME_Fraud_System_Colab.ipynb`](notebooks/MLME_Fraud_System_Colab.ipynb) runs the whole system end to end
(it was executed on Python 3.12, Colab's runtime, before submission, and the saved outputs are from that run).

## 2. Calling the API

```bash
curl -s localhost:8000/health
# {"status":"ok","primary_loaded":true,"fallback_loaded":true,"model_version":"..."}

curl -s -X POST localhost:8000/predict -H 'content-type: application/json' -d '{
  "transaction_id":"txn-42","Time":40000,"Amount":149.62,
  "V1":-1.36,"V2":-0.07,"V3":2.54,"V4":1.38,"V5":-0.34,"V6":0.46,"V7":0.24,"V8":0.10,
  "V9":0.36,"V10":0.09,"V11":-0.55,"V12":-0.62,"V13":-0.99,"V14":-0.31,"V15":1.47,
  "V16":-0.47,"V17":0.21,"V18":0.03,"V19":0.40,"V20":0.25,"V21":-0.02,"V22":0.28,
  "V23":-0.11,"V24":0.07,"V25":0.13,"V26":-0.19,"V27":0.13,"V28":-0.02}'
# {"transaction_id":"txn-42","fraud_probability":...,"is_fraud":false,"decision":"APPROVE",
#  "threshold":0.64,"model_version":"...","scorer":"primary","warnings":[]}
```

| Endpoint | Purpose |
|---|---|
| `GET /health` | liveness + loaded models (`ok` / `degraded` / `unavailable` → 503) |
| `GET /metadata` | model version, threshold, cost model, hyper-parameters, env |
| `GET /metrics` | request / error / fallback counters, in-process p50/p95/p99 |
| `POST /predict` | score one transaction |
| `POST /predict/batch` | score up to 1,000 transactions in one vectorised call |

Interactive docs: <http://localhost:8000/docs>.
Error contract: `422 INVALID_PAYLOAD` (schema), `503 MODEL_UNAVAILABLE`, `500 INTERNAL_ERROR`,
each with a JSON body and an `X-Request-ID` header.

**Graceful degradation** (all configurable by env var):

| Tier | Used when | Measured |
|---|---|---|
| 1 · LightGBM (primary) | normal operation; must answer within `LATENCY_BUDGET_MS` (default 50) | p99 ≈ 8 ms |
| 2 · Logistic-regression fallback | primary errors, exceeds the budget, or the **circuit breaker** is open (5 consecutive failures → open 30 s → half-open trial) | PR-AUC 0.748, keeps 94 % of cost savings |
| 3 · Heuristic rule `V14 ≤ −4.28` | both models unavailable (needs no model file; learned on train, tuned on validation) | PR-AUC 0.639, −48 % cost vs no model |
| 4 · `503 MODEL_UNAVAILABLE` | every tier failed | clear error, never a silent approve |

Ops kill-switches: `FORCE_FALLBACK=1` (skip the primary) and `FORCE_HEURISTIC=1` (rule only). `/health` reports the state of the
circuit breaker and the latency budget; `/metrics` counts responses per scorer and timeouts. Every degraded response says why in `warnings`
(e.g. `degraded:primary_timeout>50ms`).

## 3. Batch scoring

```bash
python -m serving.predict_batch --input data/sample_unseen.csv \
       --output reports/scored_sample.csv --id-col transaction_id
# ... DONE 2000 records in 0.03s -> ~60k records/sec
```
Output columns: `record_id, fraud_probability, is_fraud, decision, scorer, warnings`.
Exit codes: `0` ok, `1` input schema error, `3` no model available.

## 4. Docker (optional)

```bash
docker build -t fraud-api .
docker run -p 8000:8000 fraud-api
```

## 5. Repository layout

```
mini-production-ml-system/
├── README.md               this file
├── requirements.txt        pinned direct dependencies
├── requirements.lock       full pinned transitive environment
├── Makefile · Dockerfile · .github/workflows/ci.yml
├── data/
│   └── sample_unseen.csv   2,000 label-free test-window rows (full CSV fetched by `make data`)
├── artifacts/              fraud_pipeline.joblib · fallback_logreg.joblib
│                           model_metadata.json · drift_reference.json
├── src/
│   ├── config.py           paths, feature lists, split fractions, cost model
│   ├── features.py         FraudFeatureBuilder (inside the serialized pipeline)
│   ├── data_pipeline.py    fetch + checksum, cleaning, temporal split, leakage audit
│   ├── train.py            baselines, imbalance ablation, threshold tuning, export
│   ├── evaluate.py         test metrics, bootstrap CIs, cost, figures
│   └── anomaly.py          Isolation Forest (unsupervised) comparison + blend
├── serving/
│   ├── app.py              FastAPI service
│   ├── schemas.py          Pydantic request/response/error contracts
│   ├── model_service.py    latency budget, circuit breaker, primary → fallback → heuristic → 503
│   ├── predict_batch.py    batch scoring CLI
│   ├── benchmark.py        latency percentiles / concurrency / throughput
│   └── robustness.py       edge-case matrix
├── monitoring/
│   ├── drift.py            PSI · KS · null-rate monitor (CLI, exit code 2 on ALERT)
│   └── simulate_drift.py   natural + injected drift experiment
├── tests/                  schemas, inference, resilience, API contract, drift (46 tests)
├── scripts/validate_system.py   one-command end-to-end validation (10 steps, 83 checks)
├── notebooks/              Colab walkthrough (executed)
├── reports/                metrics JSON/CSV + figures written by the scripts
└── docs/                   EXECUTION_GUIDE.md, REQUIREMENTS_TRACEABILITY.md, architecture diagram, report PDF + its generator
```

## 6. Design summary

* **Data**: ULB credit-card dataset (284,807 European card transactions over 48 h, 492 frauds;
  V1–V28 are PCA components released by the data owner). 1,081 exact duplicate rows are dropped.
* **Split**: strict time cutoffs: train 0–33.4 h · validation 33.4–40.3 h · test 40.3–48 h.
  Every val/test transaction is later than every training transaction; `split_audit.json`
  records the leakage checks.
* **Leakage safeguards**: all preprocessing (amount cap, outlier clip bounds, median imputer,
  scaler) lives inside one sklearn `Pipeline` that is fitted on the training window only. Raw `Time`
  is not a feature; only the cyclical hour-of-day is used.
* **Model**: LightGBM with √(neg/pos) class weighting, chosen over unweighted and full-ratio
  weighting by validation PR-AUC. The threshold minimises expected cost
  (missed fraud = amount + €15, false alarm = €5) on validation, and test is scored once.
* **Anomaly view**: an Isolation Forest fitted *without labels* reaches test PR-AUC 0.066
  (51× prevalence) versus 0.793 for LightGBM. A rank blend tuned on validation picks weight 1.0
  (pure LightGBM), so anomaly scores are kept for cold-start and novelty monitoring rather than blended in (`python -m src.anomaly`).
* **Monitoring**: PSI (warn 0.10 / alert 0.25), KS statistic, and per-feature null rate, measured
  against a rolling recent reference (for alerting) and against the training reference (for lineage),
  plus delayed-label rolling PR-AUC.

Requirement-by-requirement mapping: [`docs/REQUIREMENTS_TRACEABILITY.md`](docs/REQUIREMENTS_TRACEABILITY.md).

Full write-up: [`docs/MLME_Assignment_2025em1200357_Tarun_Malik.pdf`](docs/MLME_Assignment_2025em1200357_Tarun_Malik.pdf) (generated from the result files by `docs/build_report.py`).

**Data source & licence:** Machine Learning Group – ULB, *Credit Card Fraud Detection*
(Kaggle, ODbL 1.0); Dal Pozzolo et al., “Calibrating Probability with Undersampling for
Unbalanced Classification”, IEEE CIDM 2015. The mirror used is verified by SHA-256 in `src/config.py`.
