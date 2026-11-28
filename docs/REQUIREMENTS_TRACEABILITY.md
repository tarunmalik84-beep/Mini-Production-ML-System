# Requirements traceability

Every requirement of the assignment brief (*Design & Build a Mini Production ML System*, Option B), mapped to where it is met. Automated evidence: `python -m scripts.validate_system` → **10/10 steps, 83/83 checks passed** (Python 3.13.18). Deployed model: `lgbm_wsqrt_nl31-6e764aab5a`.

## Option B · Financial Transaction Fraud Detection — key focus

| Requirement | Report | Code | Evidence |
|---|---|---|---|
| Real-time / near-real-time detection | §1 serving paradigm; §4 | `serving/app.py` `POST /predict`, `/predict/batch` | S5 7/7 |
| Extreme class imbalance (<1 % fraud) | §2 table (0.20/0.10/0.13 %); §3.2 | `src/train.py` scale_pos_weight ablation + cost threshold | S2 11/11 |
| Low-latency REST API design | §4, §5.1 | `serving/app.py`, `serving/model_service.py` (load once, n_jobs=1) | S7 9/9 |
| Schema payload validation | §4 validation, §5.2 | `serving/schemas.py` (Pydantic v2, extra=forbid, ranges) | S4, S8 7/7 |
| p95/p99 latency benchmarking | §5.1 table + Fig. 6 | `serving/benchmark.py` → `reports/benchmark.json` | p50/p95/p99 4.7/6.6/7.6 ms |
| Fallback logic under service degradation | §5.4 + Fig. 8 | `serving/model_service.py` (budget, breaker, 4 tiers) | slow model p99 210→56 ms |

## Phase 1 · Problem formulation, ingestion & leak-free splitting

| Requirement | Report | Code | Evidence |
|---|---|---|---|
| Business objective, feature space, target, serving paradigm | §1 | `src/config.py` (features, cost model) | — |
| Justified split; strict time cut-off for temporal data | §2 (timestamps, 60/20/20 of the timeline) | `src/data_pipeline.py` `temporal_split()` | S1 9/9 |
| Stratified alternative considered | §2 (prior shift would be hidden) | — | — |
| Preprocessing fitted on train only, transform elsewhere | §2 audit, §3.1 | single sklearn `Pipeline` in `src/train.py`; `src/features.py` | S1 audit |

## Phase 2 · Preprocessing, baseline & model engineering

| Requirement | Report | Code | Evidence |
|---|---|---|---|
| Interpretable baseline | §3.2 (dummy, heuristic rule, logistic regression) | `src/train.py`, `src/evaluate.py` | S2/S3 9/9 |
| Appropriate model; imbalance via class weight / threshold, not oversampling | §3.2 ablation, §3.3 | `src/train.py` | S2 |
| Justified metrics (PR-AUC, F1-macro, cost) | §1 (why not accuracy), §3.3 table | `src/evaluate.py` | PR-AUC 0.793, F1-macro 0.894, cost €3,067 |
| Artifact serialization | §4 decoupled artifacts | `artifacts/*.joblib`, `model_metadata.json` | S2 re-train reproduces committed predictions |

## Phase 3 · Production architecture & inference

| Requirement | Report | Code | Evidence |
|---|---|---|---|
| Online path: /health + /predict + schema validation | §4 endpoint table | `serving/app.py`, `serving/schemas.py` | S5 7/7 |
| Batch path: CLI, unseen files, vectorised, logs, record IDs | §4 batch path | `serving/predict_batch.py` | S6 6/6 |
| README + pinned requirements (Docker optional) | §6 | `README.md`, `requirements.txt`, `requirements.lock`, `Dockerfile` | S0 15/15 |
| Architecture diagram | Fig. 5 | `docs/architecture.dot/.png` | — |

## Phase 4 · Operational analysis, profiling & drift

| Requirement | Report | Code | Evidence |
|---|---|---|---|
| Latency percentiles / throughput | §5.1 | `serving/benchmark.py` | S7 9/9 |
| Robustness: missing values, unseen categories, outliers, malformed | §5.2 (18-case matrix) | `serving/robustness.py` | S8 7/7 |
| Monitoring blueprint: PSI/KS, system metrics, alert + retrain thresholds | §5.3 tables + Fig. 7 | `monitoring/drift.py`, `monitoring/simulate_drift.py` | S9 8/8 |
| Fallback & reliability | §5.4 | `serving/model_service.py` | S4 resilience tests, S8 |

## Submission rules

| Requirement | Report | Code | Evidence |
|---|---|---|---|
| Single consolidated PDF | `docs/MLME_Assignment_2025em1200357_Tarun_Malik.pdf` (10 pages) | — | upload only this file |
| Clickable public repo link on title page and in Section 6 | page 1 and §6 | — | both links verified |
| 6–10 pages, headings, diagrams, metric tables | 10 pages incl. Appendix A | — | — |
| File naming MLME_Assignment_<ID>_<Name>.pdf | ✔ | — | — |
| Recommended repository structure | §6 layout | all listed files present (+ extras) | — |

## Extras (beyond the brief; do not change the deployed model's output)

| Requirement | Report | Code | Evidence |
|---|---|---|---|
| Latency budget + circuit breaker | §5.4, Fig. 8 | `serving/model_service.py` | tests + S7 fault injection |
| Heuristic rule tier (and baseline) | §3.2, §3.3, §5.4 | `src/train.py fit_heuristic`, `model_service._heuristic` | S3, S8 |
| Anomaly-detection comparison | §3.3 bullet, Fig. 4 | `src/anomaly.py` | IForest PR-AUC 0.066 vs 0.793; blend w=1.0 |

## Extras do not change the final output

Verified by comparing the commit before the extras (`d48939c`) with the current code on identical inputs:

| What was compared | Result |
|---|---|
| `fraud_pipeline.joblib`, `fallback_logreg.joblib` | byte-identical (same SHA-256) |
| All test metrics of the deployed model, baseline and dummy | identical (PR-AUC, F1, cost, TP/FP/FN, thresholds) |
| Batch CLI on 2,000 unseen rows | identical probabilities (max diff 0.0), decisions, warnings, ids |
| 50 single `/predict` + 200 `/predict/batch` API responses | identical in every field except the version label (date-based → content hash, so identical models now keep one label) |
| 422 error contract | identical |
| `/health` | all original fields unchanged; three fields added (`heuristic_available`, `circuit_breaker`, `latency_budget_ms`) |
| Normal-path latency (HTTP, interleaved A/B: budget off vs on) | p50 +0.5 ms, p95 +0.3 ms, p99 +0.1 ms; far below the 50 ms SLO |

The extras only change behaviour when something is wrong (a slow or failed model), plus one additional baseline row and one additional analysis (anomaly detection) in the report.
