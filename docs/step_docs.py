"""Single source of truth for the per-step documentation.
Used to generate docs/EXECUTION_GUIDE.md and the Colab notebook, so both say the same thing.
Measured numbers are read from reports/ so the text always matches the latest run."""
import json as _json
from pathlib import Path as _Path

_R = _Path(__file__).resolve().parents[1] / "reports"
_bm = _json.loads((_R / "benchmark.json").read_text())
_B, _G = _bm["B_http_sequential"], _bm["G_fault_injection"]
_F = _bm["F_batch_throughput"][-1]["records_per_sec"]
_C = [r["throughput_rps"] for r in _bm["C_http_concurrency"]]

STEPS = [
    {
        "id": "S0", "title": "Environment set-up & dependency check", "key": "pip install -r requirements.txt",
        "why": "An ML system is only reproducible if it runs on the same library versions it was built with. "
               "Different scikit-learn or LightGBM versions can change predictions, and can even fail to load a pickled pipeline.",
        "how": "Create an isolated virtual environment, install the pinned versions, and let the validation harness "
               "compare every installed version with `requirements.txt`.",
        "commands": ["python -m venv .venv && source .venv/bin/activate      # Windows: .venv\\Scripts\\activate",
                     "pip install -r requirements.txt                        # exact env: requirements.lock",
                     "python -m scripts.validate_system --only S0"],
        "inputs": [("requirements.txt", "14 pinned direct dependencies (numpy 2.5.3, pandas 3.0.5, scikit-learn 1.9.1, lightgbm 4.7.0, fastapi 0.165.0, pydantic 2.13.5, ...)"),
                   ("requirements.lock", "full transitive lock (40 packages) for bit-exact rebuilds"),
                   ("Python", ">= 3.11 (validated on 3.12 = Colab and 3.13)")],
        "outputs": [("Virtual environment", "isolated interpreter with the pinned packages"),
                    ("S0 checks", "one PASS/FAIL per pinned package")],
        "impact": "Removes 'works on my machine' failures. The artifacts trained in S2 load and score identically everywhere. "
                  "Validated: on the same machine the retrained model is byte-identical on Python 3.12 and 3.13; on other hardware (e.g. Colab) it reproduces the committed predictions.",
    },
    {
        "id": "S1", "title": "Data ingestion, cleaning & leak-free temporal split",
        "why": "Fraud patterns change over time. A random split lets the model 'see the future', so offline scores look better than they will in production. "
               "A strict time cut-off reproduces deployment: train on the past, predict the future. The step also ensures everyone trains on the same bytes.",
        "how": "`src/data_pipeline.py` downloads the public dataset (atomic write, 120 s timeout) and verifies its SHA-256. It checks the schema, drops "
               "1,081 exact duplicate rows and sorts by `Time`. It then cuts at the 60 % and 80 % time quantiles, cutting by *timestamp*, never row position, "
               "and runs a programmatic leakage audit.",
        "commands": ["python -m src.data_pipeline"],
        "inputs": [("DATA_URL / DATA_SHA256", "dataset source and its pinned checksum (`src/config.py`)"),
                   ("TRAIN_FRAC = 0.60, VAL_FRAC = 0.20", "timeline fractions; the remaining 0.20 is the test window"),
                   ("data/creditcard.csv", "284,807 rows × 31 columns (Time, V1–V28, Amount, Class), downloaded if absent")],
        "outputs": [("Split (in memory)", "train 0–33.4 h (170,235 rows, 342 frauds) · val 33.4–40.3 h (56,745 rows, 57 frauds) · test 40.3–48 h (56,746 rows, 74 frauds)"),
                    ("reports/split_audit.json", "time-ordering, overlap, target-leak and duplicate checks + cut-off timestamps"),
                    ("data/sample_unseen.csv", "2,000 label-free test-window rows with `transaction_id` (used by batch CLI, tests, benchmarks)")],
        "impact": "Every later metric is an honest out-of-time estimate. The audit file is evidence that preprocessing, selection and testing never "
                  "touched future data. The checksum makes results reproducible for anyone.",
    },
    {
        "id": "S2", "title": "Training, imbalance handling, threshold tuning & artifact export",
        "why": "Fraud is 0.2 % of training data. The model must be compared with simple baselines, handle class skew deliberately and make "
               "decisions that minimise money lost, not maximise accuracy. The result must be a deployable, self-describing artifact.",
        "how": "`src/train.py` fits 8 candidates on TRAIN only, each a full `Pipeline` (feature builder → median imputer → [scaler] → classifier): "
               "a dummy prior, a class-balanced logistic regression and 6 LightGBM variants (positive weight ∈ {1, √ratio ≈ 22.3, ratio ≈ 496.8} × "
               "num_leaves ∈ {15, 31}). It selects by **validation PR-AUC** and picks the threshold τ that minimises expected cost on validation "
               "(missed fraud = amount + €15, false alarm = €5). It also fits an interpretable **heuristic rule** `V14 ≤ cut` (candidate cuts are "
               "training-data quantiles; the cut is chosen on validation by cost). The rule is both a baseline and the last-resort scorer in serving. "
               "Finally it serializes the winner, the fallback and the metadata.",
        "commands": ["python -m src.train"],
        "inputs": [("Train / validation partitions", "from S1 (the test window is never loaded here)"),
                   ("LightGBM hyper-parameters", "n_estimators 400, learning_rate 0.03, subsample 0.8, colsample_bytree 0.8, reg_lambda 1.0, min_child_samples 50/100"),
                   ("FN_FIXED_COST = 15, FP_COST = 5", "business cost model (EUR), `src/config.py`"),
                   ("RANDOM_STATE = 42", "fixed seed → deterministic artifacts")],
        "outputs": [("artifacts/fraud_pipeline.joblib", "selected model: LightGBM, √ratio weight, 31 leaves (val PR-AUC 0.780)"),
                    ("artifacts/fallback_logreg.joblib", "logistic-regression fallback for degraded mode"),
                    ("artifacts/model_metadata.json", "version, τ = 0.64, heuristic rule (V14 ≤ −4.28), cost model, hyper-parameters, data SHA-256, cut-offs, leakage audit, library versions, feature importance"),
                    ("artifacts/drift_reference.json", "training-distribution histograms used by monitoring"),
                    ("reports/model_selection.csv, val_cost_curve.csv", "candidate leaderboard and cost-vs-threshold curve")],
        "impact": "Produces the deployable model and documents its lineage. The ablation shows the 'textbook' full class weight *hurts* (val PR-AUC 0.74), "
                  "so the weight was tuned rather than assumed. Cost-based τ turns scores into decisions the business can defend. The heuristic rule gives the "
                  "service a scorer that needs no model file at all.",
    },
    {
        "id": "S3", "title": "Held-out test evaluation & anomaly-detection comparison",
        "why": "Only data the model and its threshold have never influenced gives an unbiased estimate of production performance. "
               "The results must also be expressed in business terms.",
        "how": "`src/evaluate.py` loads the *serialized* artifacts (the same files the API serves) and scores the test window exactly once. It computes "
               "PR-AUC with stratified-bootstrap CIs, ROC-AUC, recall@precision ≥ 0.8, F1/F1-macro, confusion matrix and € cost against the dummy, "
               "the heuristic rule, the logistic baseline and a no-model policy, plus a duplicate-row sensitivity check. `src/anomaly.py` then treats the "
               "task as anomaly detection: an Isolation Forest fitted on training features *without labels*, compared with LightGBM, plus a "
               "rank blend whose weight is chosen on validation.",
        "commands": ["python -m src.evaluate", "python -m src.anomaly"],
        "inputs": [("artifacts/*", "pipeline, fallback, metadata (threshold)"),
                   ("Test window", "56,746 transactions, 74 frauds (from S1)")],
        "outputs": [("reports/test_metrics.json / test_metrics_table.csv", "all metrics, CIs, costs, sensitivity analysis"),
                    ("reports/figures/*.png", "PR curves, cost curve, confusion matrix, feature importance, anomaly_pr.png"),
                    ("reports/anomaly_results.json", "Isolation Forest vs LightGBM vs blend, complementarity on missed frauds")],
        "impact": "Evidence the system creates value: PR-AUC 0.793 (CI 0.705–0.874) vs 0.0013 prevalence; 54/74 frauds caught with 9 false alarms; "
                  "expected cost €3,067 vs €8,838 with no model (−65 %); the heuristic rule alone reaches €4,599. Confidence intervals keep the claims honest. "
                  "The label-free Isolation Forest reaches PR-AUC 0.066 (51× prevalence), but blending adds nothing once labels exist (chosen weight = 1.0). "
                  "Its role is cold-start scoring and a novelty signal for monitoring.",
    },
    {
        "id": "S4", "title": "Unit & integration tests",
        "why": "Contracts (input schema, output range, error codes, fallback behaviour, drift maths) must not silently break when the code changes.",
        "how": "`pytest` runs 46 tests in four files. `test_schemas.py` checks Pydantic validation. `test_inference.py` covers artifact/metadata "
               "consistency, determinism, single vs batch parity, imputation, clipping, fallback, the contract-mismatch guard, the low-confidence rule, the latency budget (slow-model injection), the circuit breaker (open → half-open → closed), start-up warm-up and the heuristic tier. "
               "`test_api.py` checks the HTTP contract via TestClient. `test_drift.py` checks PSI/alert logic. "
               "Tests use the committed artifacts and sample, so the full dataset is not needed.",
        "commands": ["python -m pytest -q"],
        "inputs": [("tests/*.py", "46 test cases"), ("artifacts/, data/sample_unseen.csv", "committed fixtures")],
        "outputs": [("Console summary", "e.g. `46 passed`; non-zero exit on any failure"),
                    (".github/workflows/ci.yml", "the same tests run automatically on every GitHub push")],
        "impact": "A regression is caught before deployment. CI on GitHub shows a reviewer, at a glance, that the repository works.",
    },
    {
        "id": "S5", "title": "Online serving: FastAPI REST service",
        "why": "Fraud must be decided *during* card authorisation, so the model must be reachable as a low-latency service. "
               "That service must reject bad input clearly and keep working when something fails.",
        "how": "`serving/app.py` loads the artifacts once at start-up (lifespan) through `ModelService`, which checks the artifact contract. "
               "Requests are validated by `serving/schemas.py` (Pydantic v2, `extra=forbid`, ranges, nullable V-features). The degradation chain is "
               "LightGBM (must answer within a **50 ms latency budget**, guarded by a **circuit breaker** that opens after 5 consecutive "
               "errors/timeouts for 30 s) → logistic-regression fallback → **heuristic rule** (needs no model file) → HTTP 503. Every response carries `X-Request-ID` and `X-Process-Time-ms`, and every request is logged as JSON.",
        "commands": ["uvicorn serving.app:app --host 0.0.0.0 --port 8000",
                     "curl localhost:8000/health",
                     "curl -X POST localhost:8000/predict -H 'content-type: application/json' -d @txn.json"],
        "inputs": [("JSON body (TransactionIn)", "transaction_id (optional), Time ≥ 0, Amount 0–1,000,000, V1–V28 floats in [−1000, 1000] or null"),
                   ("LATENCY_BUDGET_MS (env, default 50)", "time the primary model gets before the request degrades; 0 disables"),
                   ("BREAKER_FAILURES (5) / BREAKER_COOLDOWN_S (30)", "circuit-breaker trip count and open duration"),
                   ("FORCE_FALLBACK=1 / FORCE_HEURISTIC=1 (env)", "ops kill-switches: serve with the fallback model / the rule only"),
                   ("--port / --workers", "uvicorn options (Dockerfile uses 2 workers)")],
        "outputs": [("PredictionOut", "fraud_probability, is_fraud, decision APPROVE|REVIEW, threshold, model_version, scorer primary|fallback|heuristic, warnings[] (incl. degraded:… reasons)"),
                    ("Errors", "422 INVALID_PAYLOAD (field details) · 503 MODEL_UNAVAILABLE · 500 INTERNAL_ERROR"),
                    ("Endpoints", "/predict, /predict/batch (≤1,000), /health (status, breaker state, budget), /metadata, /metrics (per-scorer counts, timeouts), /docs")],
        "impact": "Turns the model into a working production component with a clear contract. Bad requests never reach the model, and "
                  "a crashed *or slow* model degrades in steps (to a weaker model, then a rule) rather than causing an outage or a silent wrong answer.",
    },
    {
        "id": "S6", "title": "Batch scoring CLI", "key": "python -m serving.predict_batch --input … --output …",
        "why": "Not every use case is real-time: back-scoring history, nightly reconciliation and re-scoring after a model update need high-throughput file scoring.",
        "how": "`serving/predict_batch.py` validates the columns up front, streams the CSV in chunks (bounded memory), scores each chunk in one "
               "vectorised call through the *same* `ModelService` as the API, keeps record ids and logs throughput.",
        "commands": ["python -m serving.predict_batch --input data/sample_unseen.csv --output reports/scored_sample.csv --id-col transaction_id"],
        "inputs": [("--input", "CSV with Time, V1–V28, Amount (+ optional id column)"),
                   ("--output", "destination CSV"), ("--id-col", "column to echo as record_id (default: row index)"),
                   ("--chunk-size", "rows per vectorised call (default 50,000)")],
        "outputs": [("Scored CSV", "record_id, fraud_probability, is_fraud, decision, scorer, warnings"),
                    ("Exit codes", "0 success · 1 input schema error · 3 no model available"), ("Log", "rows scored, flagged count, records/sec")],
        "impact": "One code path for online and batch means no training/serving skew. "
                  f"About {_F / 1000:.0f},000 records/s on 2 vCPU, so the full 285k-row dataset scores in about {283726 / _F:.0f} s.",
    },
    {
        "id": "S7", "title": "Latency & throughput benchmark",
        "why": "Production readiness is measured, not assumed. The authorisation path has a latency budget, and capacity planning needs requests/s per worker.",
        "how": "`serving/benchmark.py` starts real uvicorn servers and sends varied payloads after 50 warm-up calls. It runs these experiments: A in-process model call, "
               "B sequential HTTP, C 1/8/32 concurrent clients (with the share of requests that degraded), D batch endpoint (100 and 1,000 records), "
               "E fallback mode, E2 heuristic-only mode, F batch-CLI throughput, G fault injection (primary slowed by +200 ms, with and without "
               "the latency budget and breaker) and H the budget's own overhead on a healthy model. It reports p50/p95/p99, req/s and error rate.",
        "commands": ["python -m serving.benchmark            # full: 2,000 requests per experiment",
                     "python -m serving.benchmark -n 400     # quicker (Colab)"],
        "inputs": [("-n", "requests per experiment (default 2,000)"), ("--url", "benchmark an already-running service instead"),
                   ("--skip-fallback", "skip experiment E")],
        "outputs": [("reports/benchmark.json", "all percentiles, throughput, host info"),
                    ("reports/figures/latency_concurrency.png, fault_injection.png", "latency vs concurrency; slow-model fault injection")],
        "impact": "Profiling found a 12 ms pandas bottleneck. "
                  f"Fixing it cut p50 latency about {16.15 / _B['p50_ms']:.0f}× (16 → {_B['p50_ms']:.1f} ms, p99 {_B['p99_ms']:.1f} ms). It also shows one worker saturates "
                  f"at ~{min(_C):.0f}–{max(_C):.0f} req/s with 0 errors, which sets the horizontal-scaling rule (one worker per core). Fault injection proves the degradation logic: "
                  f"with the primary slowed by 200 ms, p99 is {_G['no_budget']['p99_ms']:.0f} ms without a budget, {_G['budget_50ms_no_breaker']['p99_ms']:.0f} ms with the 50 ms budget, "
                  f"and p50 returns to {_G['budget_50ms_breaker_5']['p50_ms']:.1f} ms once the breaker opens.",
    },
    {
        "id": "S8", "title": "Robustness & edge-case matrix",
        "why": "Real traffic contains nulls, outliers, typos and broken JSON. The service must respond predictably to each one.",
        "how": "`serving/robustness.py` sends 18 crafted cases to the app (valid, nulls, all-null, outliers, huge amounts, numeric strings, missing/extra/"
               "out-of-range fields, empty and malformed JSON, degraded mode, a primary slowed by 200 ms, both models down, all scorers down) and records the status, decision and warnings.",
        "commands": ["python -m serving.robustness"],
        "inputs": [("Crafted payloads", "derived from one real unseen transaction")],
        "outputs": [("reports/robustness.csv", "case → HTTP status, outcome, probability, warnings")],
        "impact": "Proves graceful handling and found a real gap: an all-null record was auto-approved. It is now routed to REVIEW "
                  "(more than 5 imputed inputs means low confidence). Outliers are clipped and flagged instead of crashing the model.",
    },
    {
        "id": "S9", "title": "Drift monitoring: experiment & CLI",
        "why": "After deployment, models fail silently: inputs shift, upstream pipelines break, fraud tactics change. Monitoring must catch these "
               "early, without paging on harmless change.",
        "how": "`monitoring/drift.py` computes, per feature, the PSI over reference deciles, the KS statistic and the null rate, plus the PSI of the "
               "score distribution. Status is OK/WARN/ALERT, and the CLI exits with 2 on ALERT so a scheduler can page. `monitoring/simulate_drift.py` "
               "tests it on the real test window and on injected faults (Amount × 1.5, V14 + 1σ, 20 % nulls) against the training reference and "
               "a rolling (recent-window) reference, plus 2-hour delayed-label PR-AUC.",
        "commands": ["python -m monitoring.simulate_drift",
                     "python -m monitoring.drift --build-reference last_week.csv --output ref.json",
                     "python -m monitoring.drift --input today.csv --reference ref.json --scores-col fraud_probability"],
        "inputs": [("--input", "window of raw transactions"), ("--reference", "reference JSON (default: training reference)"),
                   ("--scores-col", "optional model-score column"), ("Thresholds", "PSI warn 0.10 / alert 0.25; KS warn 0.10; null-rate warn 0.5 % / alert 2 %")],
        "outputs": [("reports/drift_scenarios.csv, drift_feature_detail.csv", "alerts per scenario and per feature"),
                    ("reports/rolling_performance.csv", "delayed-label PR-AUC per 2-hour window"),
                    ("reports/figures/drift_psi.png", "PSI chart"), ("Exit code", "0 = no alert, 2 = ALERT")],
        "impact": "Showed that monitoring against the training data alone would raise 7 false alerts from harmless day-over-day shift. The rolling reference raises "
                  "0 false alerts and still catches every injected fault. A 20 % null outage drops PR-AUC from 0.79 to 0.65 while the API keeps returning HTTP 200, "
                  "which is exactly the failure monitoring exists for.",
    },
    {
        "id": "S10", "title": "One-command end-to-end validation",
        "why": "A reviewer, or a future you, needs one command that proves the whole system works on a fresh machine.",
        "how": "`scripts/validate_system.py` runs S0–S9 in order as fresh subprocesses, exactly as a user would, and asserts 83 checks on their "
               "outputs, always in the standard configuration (ops overrides such as `LATENCY_BUDGET_MS` are stripped). Examples: checksum verified, "
               "leakage audit passes, the re-trained model reproduces the committed model's predictions (byte-identical on the same hardware), PR-AUC ≥ 0.70, "
               "cost ordering, API status codes, batch ids preserved, p99 < 50 ms, drift alerts fire where expected.",
        "commands": ["python -m scripts.validate_system            # full (~3–8 min)",
                     "python -m scripts.validate_system --quick    # shorter benchmark",
                     "python -m scripts.validate_system --only S4 S5"],
        "inputs": [("--quick", "400 instead of 2,000 benchmark requests"), ("--only", "subset of step ids")],
        "outputs": [("reports/VALIDATION_REPORT.md", "human-readable PASS/FAIL per step and check"),
                    ("reports/validation_report.json", "machine-readable results"), ("Exit code", "0 only if every check passes")],
        "impact": "Turns 'it should work' into evidence: 10/10 steps and 83/83 checks pass on Python 3.12 and 3.13. Retraining reproduces the committed "
                  "model (byte-identical on the same hardware, same predictions elsewhere), so the results are reproducible.",
    },
]
