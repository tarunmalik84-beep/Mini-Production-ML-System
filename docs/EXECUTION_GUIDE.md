# Execution & Validation Guide — Mini Production ML System (Fraud Scoring)

**Student:** Tarun Malik · **ID:** 2025em1200357 · **Repository:** <https://github.com/tarunmalik84-beep/mini-production-ml-system> · [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tarunmalik84-beep/mini-production-ml-system/blob/main/notebooks/MLME_Fraud_System_Colab.ipynb)

This guide explains every step of the system: **why** it exists, **how** it runs, its **input parameters**, its **outputs** and its **impact on the
ML system**. It also covers the three ways to execute it: **(A) locally from the code, (B) on GitHub, (C) in Google Colab**.
Every step was executed and validated with `python -m scripts.validate_system`. Latest run: **10/10 steps, 83/83 checks
passed**, on Python 3.13 and on Python 3.12 (the Colab runtime). Full log: [`reports/VALIDATION_REPORT.md`](../reports/VALIDATION_REPORT.md).

## Contents
1. Step overview
2. Part A — Running the code locally (step by step)
3. Part B — GitHub: publishing, CI and submission
4. Part C — Google Colab: running the notebook
5. Part D — Troubleshooting

## 1. Step overview

| Step | What it does | Command | Main output | Validated |
|---|---|---|---|---|
| S0 | Environment set-up & dependency check | `pip install -r requirements.txt` | Virtual environment | 15/15 ✅ |
| S1 | Data ingestion, cleaning & leak-free temporal split | `python -m src.data_pipeline` | Split (in memory) | 9/9 ✅ |
| S2 | Training, imbalance handling, threshold tuning & artifact export | `python -m src.train` | artifacts/fraud_pipeline.joblib | 11/11 ✅ |
| S3 | Held-out test evaluation & anomaly-detection comparison | `python -m src.evaluate` | reports/test_metrics.json / test_metrics_table.csv | 9/9 ✅ |
| S4 | Unit & integration tests | `python -m pytest -q` | Console summary | 2/2 ✅ |
| S5 | Online serving: FastAPI REST service | `uvicorn serving.app:app --host 0.0.0.0 --port 8000` | PredictionOut | 7/7 ✅ |
| S6 | Batch scoring CLI | `python -m serving.predict_batch --input … --output …` | Scored CSV | 6/6 ✅ |
| S7 | Latency & throughput benchmark | `python -m serving.benchmark` | reports/benchmark.json | 9/9 ✅ |
| S8 | Robustness & edge-case matrix | `python -m serving.robustness` | reports/robustness.csv | 7/7 ✅ |
| S9 | Drift monitoring: experiment & CLI | `python -m monitoring.simulate_drift` | reports/drift_scenarios.csv, drift_feature_detail.csv | 8/8 ✅ |
| S10 | One-command end-to-end validation | `python -m scripts.validate_system` | reports/VALIDATION_REPORT.md | 83/83 ✅ |

Data flow: `creditcard.csv` → **S1** split → **S2** artifacts → (**S3** evaluation · **S5** API · **S6** batch) → **S7–S9** operational checks → **S10** validation report.

## 2. Part A — Running the code locally

**Prerequisites.** Python ≥ 3.11, git and about 500 MB of disk space (the dataset is 102 MB). No GPU needed. Tested on Linux with 2 vCPU. macOS and Windows use the same
commands; on Windows, activate the venv with `.venv\Scripts\activate` and use the `python -m …` commands instead of `make`.

```bash
git clone https://github.com/tarunmalik84-beep/mini-production-ml-system.git
cd mini-production-ml-system
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The trained artifacts are committed, so **S4–S8 work immediately after cloning**. S1–S3 and S9 need the dataset, which S1 downloads automatically.
Run the steps in order:

### S0 · Environment set-up & dependency check

**Why this step.** An ML system is only reproducible if it runs on the same library versions it was built with. Different scikit-learn or LightGBM versions can change predictions, and can even fail to load a pickled pipeline.

**How it runs.** Create an isolated virtual environment, install the pinned versions, and let the validation harness compare every installed version with `requirements.txt`.

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt                        # exact env: requirements.lock
python -m scripts.validate_system --only S0
```

| Input / parameter | Description |
|---|---|
| `requirements.txt` | 14 pinned direct dependencies (numpy 2.5.3, pandas 3.0.5, scikit-learn 1.9.1, lightgbm 4.7.0, fastapi 0.165.0, pydantic 2.13.5, ...) |
| `requirements.lock` | full transitive lock (40 packages) for bit-exact rebuilds |
| Python | >= 3.11 (validated on 3.12 = Colab and 3.13) |

| Output | Description |
|---|---|
| Virtual environment | isolated interpreter with the pinned packages |
| S0 checks | one PASS/FAIL per pinned package |

**Validation (15/15 checks passed, 0.0 s).** ✅ Python >= 3.11; ✅ numpy==2.5.3; ✅ pandas==3.0.5; ✅ scipy==1.18.1; ✅ scikit-learn==1.9.1; ✅ lightgbm==4.7.0; ✅ joblib==1.6.0; ✅ fastapi==0.165.0; ✅ starlette==1.7.0; ✅ pydantic==2.13.5; ✅ pydantic_core==2.46.5; ✅ uvicorn==0.54.0; ✅ matplotlib==3.11.2; ✅ httpx==0.29.0; ✅ pytest==9.1.1

**Impact on the ML system.** Removes 'works on my machine' failures. The artifacts trained in S2 load and score identically everywhere. Validated: on the same machine the retrained model is byte-identical on Python 3.12 and 3.13; on other hardware (e.g. Colab) it reproduces the committed predictions.

### S1 · Data ingestion, cleaning & leak-free temporal split

**Why this step.** Fraud patterns change over time. A random split lets the model 'see the future', so offline scores look better than they will in production. A strict time cut-off reproduces deployment: train on the past, predict the future. The step also ensures everyone trains on the same bytes.

**How it runs.** `src/data_pipeline.py` downloads the public dataset (atomic write, 120 s timeout) and verifies its SHA-256. It checks the schema, drops 1,081 exact duplicate rows and sorts by `Time`. It then cuts at the 60 % and 80 % time quantiles, cutting by *timestamp*, never row position, and runs a programmatic leakage audit.

```bash
python -m src.data_pipeline
```

| Input / parameter | Description |
|---|---|
| `DATA_URL / DATA_SHA256` | dataset source and its pinned checksum (`src/config.py`) |
| `TRAIN_FRAC = 0.60, VAL_FRAC = 0.20` | timeline fractions; the remaining 0.20 is the test window |
| `data/creditcard.csv` | 284,807 rows × 31 columns (Time, V1–V28, Amount, Class), downloaded if absent |

| Output | Description |
|---|---|
| Split (in memory) | train 0–33.4 h (170,235 rows, 342 frauds) · val 33.4–40.3 h (56,745 rows, 57 frauds) · test 40.3–48 h (56,746 rows, 74 frauds) |
| `reports/split_audit.json` | time-ordering, overlap, target-leak and duplicate checks + cut-off timestamps |
| `data/sample_unseen.csv` | 2,000 label-free test-window rows with `transaction_id` (used by batch CLI, tests, benchmarks) |

**Validation (9/9 checks passed, 2.5 s).** ✅ exit code 0; ✅ dataset SHA-256 verified; ✅ exact duplicates removed (284,807 -> 283,726); ✅ strict time ordering train < val < test; ✅ no row overlap between partitions; ✅ target not among model inputs; ✅ raw Time not used as a feature; ✅ every partition contains frauds; ✅ unseen sample: 2,000 rows, has ids, no label

**Impact on the ML system.** Every later metric is an honest out-of-time estimate. The audit file is evidence that preprocessing, selection and testing never touched future data. The checksum makes results reproducible for anyone.

### S2 · Training, imbalance handling, threshold tuning & artifact export

**Why this step.** Fraud is 0.2 % of training data. The model must be compared with simple baselines, handle class skew deliberately and make decisions that minimise money lost, not maximise accuracy. The result must be a deployable, self-describing artifact.

**How it runs.** `src/train.py` fits 8 candidates on TRAIN only, each a full `Pipeline` (feature builder → median imputer → [scaler] → classifier): a dummy prior, a class-balanced logistic regression and 6 LightGBM variants (positive weight ∈ {1, √ratio ≈ 22.3, ratio ≈ 496.8} × num_leaves ∈ {15, 31}). It selects by **validation PR-AUC** and picks the threshold τ that minimises expected cost on validation (missed fraud = amount + €15, false alarm = €5). It also fits an interpretable **heuristic rule** `V14 ≤ cut` (candidate cuts are training-data quantiles; the cut is chosen on validation by cost). The rule is both a baseline and the last-resort scorer in serving. Finally it serializes the winner, the fallback and the metadata.

```bash
python -m src.train
```

| Input / parameter | Description |
|---|---|
| `Train / validation partitions` | from S1 (the test window is never loaded here) |
| LightGBM hyper-parameters | n_estimators 400, learning_rate 0.03, subsample 0.8, colsample_bytree 0.8, reg_lambda 1.0, min_child_samples 50/100 |
| FN_FIXED_COST = 15, FP_COST = 5 | business cost model (EUR), `src/config.py` |
| RANDOM_STATE = 42 | fixed seed → deterministic artifacts |

| Output | Description |
|---|---|
| `artifacts/fraud_pipeline.joblib` | selected model: LightGBM, √ratio weight, 31 leaves (val PR-AUC 0.780) |
| `artifacts/fallback_logreg.joblib` | logistic-regression fallback for degraded mode |
| `artifacts/model_metadata.json` | version, τ = 0.64, heuristic rule (V14 ≤ −4.28), cost model, hyper-parameters, data SHA-256, cut-offs, leakage audit, library versions, feature importance |
| `artifacts/drift_reference.json` | training-distribution histograms used by monitoring |
| `reports/model_selection.csv, val_cost_curve.csv` | candidate leaderboard and cost-vs-threshold curve |

**Validation (11/11 checks passed, 49.4 s).** ✅ exit code 0; ✅ 4 artifacts written; ✅ 8 candidates evaluated on VALIDATION; ✅ selected model is a LightGBM candidate; ✅ selected model beats logistic baseline on val PR-AUC; ✅ dummy baseline PR-AUC ~ prevalence (< 0.01); ✅ decision threshold in (0,1); ✅ model_version is content-addressed (stable across identical re-trains); ✅ metadata records data hash, cut-offs, env versions; ✅ re-trained fraud_pipeline.joblib reproduces committed predictions (2,000 unseen rows); ✅ re-trained fallback_logreg.joblib reproduces committed predictions (2,000 unseen rows)

**Impact on the ML system.** Produces the deployable model and documents its lineage. The ablation shows the 'textbook' full class weight *hurts* (val PR-AUC 0.74), so the weight was tuned rather than assumed. Cost-based τ turns scores into decisions the business can defend. The heuristic rule gives the service a scorer that needs no model file at all.

### S3 · Held-out test evaluation & anomaly-detection comparison

**Why this step.** Only data the model and its threshold have never influenced gives an unbiased estimate of production performance. The results must also be expressed in business terms.

**How it runs.** `src/evaluate.py` loads the *serialized* artifacts (the same files the API serves) and scores the test window exactly once. It computes PR-AUC with stratified-bootstrap CIs, ROC-AUC, recall@precision ≥ 0.8, F1/F1-macro, confusion matrix and € cost against the dummy, the heuristic rule, the logistic baseline and a no-model policy, plus a duplicate-row sensitivity check. `src/anomaly.py` then treats the task as anomaly detection: an Isolation Forest fitted on training features *without labels*, compared with LightGBM, plus a rank blend whose weight is chosen on validation.

```bash
python -m src.evaluate
python -m src.anomaly
```

| Input / parameter | Description |
|---|---|
| `artifacts/*` | pipeline, fallback, metadata (threshold) |
| Test window | 56,746 transactions, 74 frauds (from S1) |

| Output | Description |
|---|---|
| `reports/test_metrics.json / test_metrics_table.csv` | all metrics, CIs, costs, sensitivity analysis |
| `reports/figures/*.png` | PR curves, cost curve, confusion matrix, feature importance, anomaly_pr.png |
| `reports/anomaly_results.json` | Isolation Forest vs LightGBM vs blend, complementarity on missed frauds |

**Validation (9/9 checks passed, 37.9 s).** ✅ exit code 0; ✅ test PR-AUC >= 0.70; ✅ PR-AUC 95% CI lower bound >> prevalence; ✅ model cost < baseline cost < no-model cost; ✅ precision at operating point >= 0.80; ✅ duplicate rows do not inflate the score; ✅ 4 evaluation figures written; ✅ heuristic rule baseline beats no-model cost; ✅ anomaly comparison ran (Isolation Forest, labels unused)

**Impact on the ML system.** Evidence the system creates value: PR-AUC 0.793 (CI 0.705–0.874) vs 0.0013 prevalence; 54/74 frauds caught with 9 false alarms; expected cost €3,067 vs €8,838 with no model (−65 %); the heuristic rule alone reaches €4,599. Confidence intervals keep the claims honest. The label-free Isolation Forest reaches PR-AUC 0.066 (51× prevalence), but blending adds nothing once labels exist (chosen weight = 1.0). Its role is cold-start scoring and a novelty signal for monitoring.

### S4 · Unit & integration tests

**Why this step.** Contracts (input schema, output range, error codes, fallback behaviour, drift maths) must not silently break when the code changes.

**How it runs.** `pytest` runs 46 tests in four files. `test_schemas.py` checks Pydantic validation. `test_inference.py` covers artifact/metadata consistency, determinism, single vs batch parity, imputation, clipping, fallback, the contract-mismatch guard, the low-confidence rule, the latency budget (slow-model injection), the circuit breaker (open → half-open → closed), start-up warm-up and the heuristic tier. `test_api.py` checks the HTTP contract via TestClient. `test_drift.py` checks PSI/alert logic. Tests use the committed artifacts and sample, so the full dataset is not needed.

```bash
python -m pytest -q
```

| Input / parameter | Description |
|---|---|
| `tests/*.py` | 46 test cases |
| `artifacts/, data/sample_unseen.csv` | committed fixtures |

| Output | Description |
|---|---|
| Console summary | e.g. `46 passed`; non-zero exit on any failure |
| `.github/workflows/ci.yml` | the same tests run automatically on every GitHub push |

**Validation (2/2 checks passed, 3.8 s).** ✅ pytest exit code 0; ✅ all tests passed

**Impact on the ML system.** A regression is caught before deployment. CI on GitHub shows a reviewer, at a glance, that the repository works.

### S5 · Online serving: FastAPI REST service

**Why this step.** Fraud must be decided *during* card authorisation, so the model must be reachable as a low-latency service. That service must reject bad input clearly and keep working when something fails.

**How it runs.** `serving/app.py` loads the artifacts once at start-up (lifespan) through `ModelService`, which checks the artifact contract. Requests are validated by `serving/schemas.py` (Pydantic v2, `extra=forbid`, ranges, nullable V-features). The degradation chain is LightGBM (must answer within a **50 ms latency budget**, guarded by a **circuit breaker** that opens after 5 consecutive errors/timeouts for 30 s) → logistic-regression fallback → **heuristic rule** (needs no model file) → HTTP 503. Every response carries `X-Request-ID` and `X-Process-Time-ms`, and every request is logged as JSON.

```bash
uvicorn serving.app:app --host 0.0.0.0 --port 8000
curl localhost:8000/health
curl -X POST localhost:8000/predict -H 'content-type: application/json' -d @txn.json
```

| Input / parameter | Description |
|---|---|
| JSON body (TransactionIn) | transaction_id (optional), Time ≥ 0, Amount 0–1,000,000, V1–V28 floats in [−1000, 1000] or null |
| LATENCY_BUDGET_MS (env, default 50) | time the primary model gets before the request degrades; 0 disables |
| `BREAKER_FAILURES (5) / BREAKER_COOLDOWN_S (30)` | circuit-breaker trip count and open duration |
| `FORCE_FALLBACK=1 / FORCE_HEURISTIC=1 (env)` | ops kill-switches: serve with the fallback model / the rule only |
| `--port / --workers` | uvicorn options (Dockerfile uses 2 workers) |

| Output | Description |
|---|---|
| PredictionOut | fraud_probability, is_fraud, decision APPROVE|REVIEW, threshold, model_version, scorer primary|fallback|heuristic, warnings[] (incl. degraded:… reasons) |
| Errors | 422 INVALID_PAYLOAD (field details) · 503 MODEL_UNAVAILABLE · 500 INTERNAL_ERROR |
| Endpoints | /predict, /predict/batch (≤1,000), /health (status, breaker state, budget), /metadata, /metrics (per-scorer counts, timeouts), /docs |

**Validation (7/7 checks passed, 1.4 s).** ✅ GET /health -> 200 ok, breaker closed, 50 ms budget; ✅ POST /predict valid -> 200, probability in [0,1]; ✅ response echoes transaction_id + X-Request-ID header; ✅ missing field -> 422 INVALID_PAYLOAD; ✅ unknown field -> 422; ✅ POST /predict/batch 50 records -> 200, ids in order; ✅ GET /metrics counts requests and errors

**Impact on the ML system.** Turns the model into a working production component with a clear contract. Bad requests never reach the model, and a crashed *or slow* model degrades in steps (to a weaker model, then a rule) rather than causing an outage or a silent wrong answer.

### S6 · Batch scoring CLI

**Why this step.** Not every use case is real-time: back-scoring history, nightly reconciliation and re-scoring after a model update need high-throughput file scoring.

**How it runs.** `serving/predict_batch.py` validates the columns up front, streams the CSV in chunks (bounded memory), scores each chunk in one vectorised call through the *same* `ModelService` as the API, keeps record ids and logs throughput.

```bash
python -m serving.predict_batch --input data/sample_unseen.csv --output reports/scored_sample.csv --id-col transaction_id
```

| Input / parameter | Description |
|---|---|
| `--input` | CSV with Time, V1–V28, Amount (+ optional id column) |
| `--output` | destination CSV |
| `--id-col` | column to echo as record_id (default: row index) |
| `--chunk-size` | rows per vectorised call (default 50,000) |

| Output | Description |
|---|---|
| Scored CSV | record_id, fraud_probability, is_fraud, decision, scorer, warnings |
| Exit codes | 0 success · 1 input schema error · 3 no model available |
| Log | rows scored, flagged count, records/sec |

**Validation (6/6 checks passed, 0.9 s).** ✅ exit code 0; ✅ one output row per input row; ✅ record ids preserved in order; ✅ valid decisions only; ✅ throughput logged; ✅ missing required column -> exit code 1 (fail fast)

**Impact on the ML system.** One code path for online and batch means no training/serving skew. About 73,000 records/s on 2 vCPU, so the full 285k-row dataset scores in about 4 s.

### S7 · Latency & throughput benchmark

**Why this step.** Production readiness is measured, not assumed. The authorisation path has a latency budget, and capacity planning needs requests/s per worker.

**How it runs.** `serving/benchmark.py` starts real uvicorn servers and sends varied payloads after 50 warm-up calls. It runs these experiments: A in-process model call, B sequential HTTP, C 1/8/32 concurrent clients (with the share of requests that degraded), D batch endpoint (100 and 1,000 records), E fallback mode, E2 heuristic-only mode, F batch-CLI throughput, G fault injection (primary slowed by +200 ms, with and without the latency budget and breaker) and H the budget's own overhead on a healthy model. It reports p50/p95/p99, req/s and error rate.

```bash
python -m serving.benchmark            # full: 2,000 requests per experiment
python -m serving.benchmark -n 400     # quicker (Colab)
```

| Input / parameter | Description |
|---|---|
| `-n` | requests per experiment (default 2,000) |
| `--url` | benchmark an already-running service instead |
| `--skip-fallback` | skip experiment E |

| Output | Description |
|---|---|
| `reports/benchmark.json` | all percentiles, throughput, host info |
| `reports/figures/latency_concurrency.png, fault_injection.png` | latency vs concurrency; slow-model fault injection |

**Validation (9/9 checks passed, 199.0 s).** ✅ exit code 0; ✅ sequential /predict p99 < 50 ms (SLO); ✅ 0 % errors under 1/8/32 concurrent clients; ✅ batch scoring > 10,000 records/s; ✅ degraded (fallback) mode p99 < 50 ms; ✅ heuristic-only mode p99 < 50 ms; ✅ slow primary: latency budget caps p99 below 100 ms (vs >200 ms without); ✅ latency budget costs < 2 ms at p95 on a healthy model; ✅ slow primary: circuit breaker restores p50 < 10 ms

**Impact on the ML system.** Profiling found a 12 ms pandas bottleneck. Fixing it cut p50 latency about 3× (16 → 4.7 ms, p99 7.6 ms). It also shows one worker saturates at ~162–171 req/s with 0 errors, which sets the horizontal-scaling rule (one worker per core). Fault injection proves the degradation logic: with the primary slowed by 200 ms, p99 is 210 ms without a budget, 56 ms with the 50 ms budget, and p50 returns to 2.9 ms once the breaker opens.

### S8 · Robustness & edge-case matrix

**Why this step.** Real traffic contains nulls, outliers, typos and broken JSON. The service must respond predictably to each one.

**How it runs.** `serving/robustness.py` sends 18 crafted cases to the app (valid, nulls, all-null, outliers, huge amounts, numeric strings, missing/extra/out-of-range fields, empty and malformed JSON, degraded mode, a primary slowed by 200 ms, both models down, all scorers down) and records the status, decision and warnings.

```bash
python -m serving.robustness
```

| Input / parameter | Description |
|---|---|
| Crafted payloads | derived from one real unseen transaction |

| Output | Description |
|---|---|
| `reports/robustness.csv` | case → HTTP status, outcome, probability, warnings |

**Validation (7/7 checks passed, 1.7 s).** ✅ exit code 0; ✅ 16 edge cases return the expected HTTP status; ✅ all-null record routed to REVIEW (low confidence); ✅ outliers clipped and flagged, not rejected; ✅ degraded mode served by fallback; ✅ slow primary answered by fallback within budget; ✅ both models down -> heuristic rule still answers (200)

**Impact on the ML system.** Proves graceful handling and found a real gap: an all-null record was auto-approved. It is now routed to REVIEW (more than 5 imputed inputs means low confidence). Outliers are clipped and flagged instead of crashing the model.

### S9 · Drift monitoring: experiment & CLI

**Why this step.** After deployment, models fail silently: inputs shift, upstream pipelines break, fraud tactics change. Monitoring must catch these early, without paging on harmless change.

**How it runs.** `monitoring/drift.py` computes, per feature, the PSI over reference deciles, the KS statistic and the null rate, plus the PSI of the score distribution. Status is OK/WARN/ALERT, and the CLI exits with 2 on ALERT so a scheduler can page. `monitoring/simulate_drift.py` tests it on the real test window and on injected faults (Amount × 1.5, V14 + 1σ, 20 % nulls) against the training reference and a rolling (recent-window) reference, plus 2-hour delayed-label PR-AUC.

```bash
python -m monitoring.simulate_drift
python -m monitoring.drift --build-reference last_week.csv --output ref.json
python -m monitoring.drift --input today.csv --reference ref.json --scores-col fraud_probability
```

| Input / parameter | Description |
|---|---|
| `--input` | window of raw transactions |
| `--reference` | reference JSON (default: training reference) |
| `--scores-col` | optional model-score column |
| Thresholds | PSI warn 0.10 / alert 0.25; KS warn 0.10; null-rate warn 0.5 % / alert 2 % |

| Output | Description |
|---|---|
| `reports/drift_scenarios.csv, drift_feature_detail.csv` | alerts per scenario and per feature |
| `reports/rolling_performance.csv` | delayed-label PR-AUC per 2-hour window |
| `reports/figures/drift_psi.png` | PSI chart |
| Exit code | 0 = no alert, 2 = ALERT |

**Validation (8/8 checks passed, 9.3 s).** ✅ exit code 0; ✅ clean test window: 0 ALERT vs rolling reference; ✅ training reference exposes real day-over-day shift; ✅ Amount x1.5 detected (WARN); ✅ V14 +1 sd detected (ALERT); ✅ 20 % null outage detected (null-rate ALERT); ✅ drift CLI exit 0 on same-distribution window; ✅ drift CLI exit 2 (page) on shifted window

**Impact on the ML system.** Showed that monitoring against the training data alone would raise 7 false alerts from harmless day-over-day shift. The rolling reference raises 0 false alerts and still catches every injected fault. A 20 % null outage drops PR-AUC from 0.79 to 0.65 while the API keeps returning HTTP 200, which is exactly the failure monitoring exists for.

### S10 · One-command end-to-end validation

**Why this step.** A reviewer, or a future you, needs one command that proves the whole system works on a fresh machine.

**How it runs.** `scripts/validate_system.py` runs S0–S9 in order as fresh subprocesses, exactly as a user would, and asserts 83 checks on their outputs, always in the standard configuration (ops overrides such as `LATENCY_BUDGET_MS` are stripped). Examples: checksum verified, leakage audit passes, the re-trained model reproduces the committed model's predictions (byte-identical on the same hardware), PR-AUC ≥ 0.70, cost ordering, API status codes, batch ids preserved, p99 < 50 ms, drift alerts fire where expected.

```bash
python -m scripts.validate_system            # full (~3–8 min)
python -m scripts.validate_system --quick    # shorter benchmark
python -m scripts.validate_system --only S4 S5
```

| Input / parameter | Description |
|---|---|
| `--quick` | 400 instead of 2,000 benchmark requests |
| `--only` | subset of step ids |

| Output | Description |
|---|---|
| `reports/VALIDATION_REPORT.md` | human-readable PASS/FAIL per step and check |
| `reports/validation_report.json` | machine-readable results |
| Exit code | 0 only if every check passes |

**Validation.** 10/10 steps, 83/83 checks passed (Python 3.13.18).

**Impact on the ML system.** Turns 'it should work' into evidence: 10/10 steps and 83/83 checks pass on Python 3.12 and 3.13. Retraining reproduces the committed model (byte-identical on the same hardware, same predictions elsewhere), so the results are reproducible.


### Optional · Docker

**Why.** It packages the service with an exact OS, Python and dependency set, so it runs the same on any host. **How.**
```bash
docker build -t fraud-api .
docker run -p 8000:8000 fraud-api        # then: curl localhost:8000/health
```
**Inputs:** `Dockerfile` (python:3.13-slim, non-root user, health check, 2 workers), `requirements.txt`, `src/ serving/ monitoring/ artifacts/`.
**Output:** a container image serving the API on port 8000. **Impact:** deployment-ready packaging. It is optional per the assignment FAQ.

## 3. Part B — GitHub: publishing, CI and submission

### B1 · Create the public repository
**Why:** the assignment requires a public Git link in the PDF that the evaluator can clone. **How:** on github.com → **New repository** →
name `mini-production-ml-system`, owner `tarunmalik84-beep`, visibility **Public**. Do **not** add a README, .gitignore or licence (the repo already has them).
**Output:** an empty repo at <https://github.com/tarunmalik84-beep/mini-production-ml-system>.

### B2 · Push the code
```bash
cd mini-production-ml-system                      # the unzipped folder (already a git repo with history)
git remote add origin https://github.com/tarunmalik84-beep/mini-production-ml-system.git
git push -u origin main
```
**Inputs:** your GitHub login (a browser prompt or a Personal Access Token as the password). **Output:** all 60+ tracked files on GitHub.
The 102 MB dataset is deliberately **not** pushed: it exceeds GitHub's 100 MB file limit and is listed in `.gitignore`. `src/data_pipeline.py`
downloads it and verifies its SHA-256 instead. **Impact:** the PDF link resolves to the exact code that produced the report.

### B3 · Continuous integration (GitHub Actions)
**Why:** shows automatically, on every push, that the repository installs and its tests pass. **How:** `.github/workflows/ci.yml` runs on
`ubuntu-latest` with Python 3.13: `pip install -r requirements.txt` → `pytest -q` → a batch-scoring smoke test. **Check it:** the repo's **Actions**
tab should show a green tick about 2 minutes after the push. **Impact:** reviewers get independent proof that the code runs.

### B4 · Verify like an evaluator
1. Open <https://github.com/tarunmalik84-beep/mini-production-ml-system> in a private/incognito window. It must load without login, which proves the repo is public.
2. Check that the README renders with the architecture diagram and the **Open in Colab** badge.
3. Optional: `git clone` it into a new folder and run `python -m scripts.validate_system --quick`.

### B5 · Freeze the submitted version (recommended)
```bash
git tag -a v1.0-submission -m "Version submitted with MLME report"
git push origin v1.0-submission
```
**Why:** later commits will not change what the grader evaluates, and the tag pins the exact code behind every number in the PDF.

### B6 · Updating later
After any change, run `python -m scripts.validate_system --quick`, then `git add -A && git commit -m "…" && git push`. CI re-runs automatically.

## 4. Part C — Google Colab: running the notebook

### C1 · Open
Click the badge [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tarunmalik84-beep/mini-production-ml-system/blob/main/notebooks/MLME_Fraud_System_Colab.ipynb) in the README (it works once the repo is public), or in Colab go to **File → Open notebook → GitHub** and enter
`tarunmalik84-beep/mini-production-ml-system`, then pick `notebooks/MLME_Fraud_System_Colab.ipynb`. The default **CPU** runtime is enough; no GPU is needed.

### C2 · Run
**Runtime → Run all.** The notebook repeats S0–S10 with the same documentation as above, then shows the tables and figures inline. Expected time
on a standard runtime is about 6–10 minutes (the dataset download is ~15 s; training ~1 min).

| Notebook section | What happens in Colab | Notes |
|---|---|---|
| Setup | `git clone` the repo into `/content/mini-production-ml-system`, `pip install -r requirements.txt` | pip may print *dependency-conflict* warnings about Colab's pre-installed packages. They are harmless: every step runs as a fresh `python -m …` subprocess using the pinned versions |
| S1–S3 | download + verify data, train, evaluate | outputs appear in the file browser under `reports/` and `artifacts/` |
| S5 | starts uvicorn **inside** the Colab VM on port 8000 and calls it with HTTP requests | the API is reachable only from the notebook (localhost), which is enough to demonstrate it. It is stopped at the end of the section |
| S7 | benchmark with `-n 400` to save time | Colab CPUs are shared, so latencies vary run to run and are usually a bit slower than a dedicated machine |
| S10 | `validate_system --quick` | prints the PASS/FAIL table |
| Download | zips `reports/` + `artifacts/` and downloads it | keep this as evidence of the Colab run |

### C3 · Good to know
* Colab sessions are temporary: files disappear when the runtime is recycled. Re-run the setup cell after a reset.
* The notebook was executed end-to-end on Python 3.12 (Colab's version) before submission. The saved outputs you see on GitHub come from that run.
* To run your own edits, change `REPO_URL` in the setup cell to point at your fork or branch.

## 5. Part D — Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `checksum mismatch` in S1 | partial/corrupted download or a different file | delete `data/creditcard.csv` and re-run S1 (the download is atomic, so retrying is safe) |
| `ModuleNotFoundError: src` | command run from the wrong folder | `cd` into the repo root; always use `python -m …` |
| `Address already in use` when starting the API | port 8000 busy | `uvicorn serving.app:app --port 8001` |
| `/health` returns `degraded` | primary artifact missing or contract mismatch, or `FORCE_FALLBACK` / `FORCE_HEURISTIC` set | re-run S2 (`python -m src.train`) or unset the variable |
| Validation S5 fails on the "50 ms budget" check after you set `os.environ["LATENCY_BUDGET_MS"]` in a notebook | (older versions) the override leaked into the checks | current version strips overrides automatically; pull the latest code and use **Runtime → Restart session and run all** |
| `/health` shows `circuit_breaker: open` | the primary failed or exceeded the latency budget 5 times in a row | check the logs (`degraded:primary_timeout` / `primary_error`); it retries automatically after 30 s. Under heavy load, add workers or raise `LATENCY_BUDGET_MS` |
| pip build errors on Python 3.10 or older | pinned versions need Python ≥ 3.11 | use Python 3.11–3.13 (or Colab) |
| Benchmark latencies higher than in the report | shared/slow CPU (e.g. Colab) | expected; compare relative numbers, and the p99 < 50 ms check still applies |
| `make: command not found` (Windows) | no GNU make | use the `python -m …` command shown for each step |
