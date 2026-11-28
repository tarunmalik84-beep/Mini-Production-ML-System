"""Generate docs/REQUIREMENTS_TRACEABILITY.md: every requirement of the assignment brief
mapped to where it is met (report section, code, automated check). Numbers are read
from the result files so the document cannot drift from the code.

    python docs/build_traceability.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "reports"
tm = json.loads((R / "test_metrics.json").read_text())
bm = json.loads((R / "benchmark.json").read_text())
val = json.loads((R / "validation_report.json").read_text())
an = json.loads((R / "anomaly_results.json").read_text())
meta = json.loads((ROOT / "artifacts" / "model_metadata.json").read_text())
D = tm["models"]["LightGBM sqrt-weighted (deployed)"]
B, G, HO = bm["B_http_sequential"], bm["G_fault_injection"], bm["H_budget_overhead"]
chk = {s["id"]: f"{sum(c['passed'] for c in s['checks'])}/{len(s['checks'])}" for s in val["steps"]}

rows = {
    "Option B · Financial Transaction Fraud Detection — key focus": [
        ("Real-time / near-real-time detection", "§1 serving paradigm; §4", "`serving/app.py` `POST /predict`, `/predict/batch`", f"S5 {chk['S5']}"),
        ("Extreme class imbalance (<1 % fraud)", "§2 table (0.20/0.10/0.13 %); §3.2", "`src/train.py` scale_pos_weight ablation + cost threshold", f"S2 {chk['S2']}"),
        ("Low-latency REST API design", "§4, §5.1", "`serving/app.py`, `serving/model_service.py` (load once, n_jobs=1)", f"S7 {chk['S7']}"),
        ("Schema payload validation", "§4 validation, §5.2", "`serving/schemas.py` (Pydantic v2, extra=forbid, ranges)", f"S4, S8 {chk['S8']}"),
        ("p95/p99 latency benchmarking", "§5.1 table + Fig. 6", "`serving/benchmark.py` → `reports/benchmark.json`",
         f"p50/p95/p99 {B['p50_ms']:.1f}/{B['p95_ms']:.1f}/{B['p99_ms']:.1f} ms"),
        ("Fallback logic under service degradation", "§5.4 + Fig. 8", "`serving/model_service.py` (budget, breaker, 4 tiers)",
         f"slow model p99 {G['no_budget']['p99_ms']:.0f}→{G['budget_50ms_no_breaker']['p99_ms']:.0f} ms"),
    ],
    "Phase 1 · Problem formulation, ingestion & leak-free splitting": [
        ("Business objective, feature space, target, serving paradigm", "§1", "`src/config.py` (features, cost model)", "—"),
        ("Justified split; strict time cut-off for temporal data", "§2 (timestamps, 60/20/20 of the timeline)", "`src/data_pipeline.py` `temporal_split()`", f"S1 {chk['S1']}"),
        ("Stratified alternative considered", "§2 (prior shift would be hidden)", "—", "—"),
        ("Preprocessing fitted on train only, transform elsewhere", "§2 audit, §3.1", "single sklearn `Pipeline` in `src/train.py`; `src/features.py`", "S1 audit"),
    ],
    "Phase 2 · Preprocessing, baseline & model engineering": [
        ("Interpretable baseline", "§3.2 (dummy, heuristic rule, logistic regression)", "`src/train.py`, `src/evaluate.py`", f"S2/S3 {chk['S3']}"),
        ("Appropriate model; imbalance via class weight / threshold, not oversampling", "§3.2 ablation, §3.3", "`src/train.py`", "S2"),
        ("Justified metrics (PR-AUC, F1-macro, cost)", "§1 (why not accuracy), §3.3 table",
         "`src/evaluate.py`", f"PR-AUC {D['pr_auc']:.3f}, F1-macro {D['f1_macro']:.3f}, cost €{D['cost_eur']:,.0f}"),
        ("Artifact serialization", "§4 decoupled artifacts", "`artifacts/*.joblib`, `model_metadata.json`", "S2 re-train reproduces committed predictions"),
    ],
    "Phase 3 · Production architecture & inference": [
        ("Online path: /health + /predict + schema validation", "§4 endpoint table", "`serving/app.py`, `serving/schemas.py`", f"S5 {chk['S5']}"),
        ("Batch path: CLI, unseen files, vectorised, logs, record IDs", "§4 batch path", "`serving/predict_batch.py`", f"S6 {chk['S6']}"),
        ("README + pinned requirements (Docker optional)", "§6", "`README.md`, `requirements.txt`, `requirements.lock`, `Dockerfile`", f"S0 {chk['S0']}"),
        ("Architecture diagram", "Fig. 5", "`docs/architecture.dot/.png`", "—"),
    ],
    "Phase 4 · Operational analysis, profiling & drift": [
        ("Latency percentiles / throughput", "§5.1", "`serving/benchmark.py`", f"S7 {chk['S7']}"),
        ("Robustness: missing values, unseen categories, outliers, malformed", "§5.2 (18-case matrix)", "`serving/robustness.py`", f"S8 {chk['S8']}"),
        ("Monitoring blueprint: PSI/KS, system metrics, alert + retrain thresholds", "§5.3 tables + Fig. 7", "`monitoring/drift.py`, `monitoring/simulate_drift.py`", f"S9 {chk['S9']}"),
        ("Fallback & reliability", "§5.4", "`serving/model_service.py`", "S4 resilience tests, S8"),
    ],
    "Submission rules": [
        ("Single consolidated PDF", "`docs/MLME_Assignment_2025em1200357_Tarun_Malik.pdf` (10 pages)", "—", "upload only this file"),
        ("Clickable public repo link on title page and in Section 6", "page 1 and §6", "—", "both links verified"),
        ("6–10 pages, headings, diagrams, metric tables", "10 pages incl. Appendix A", "—", "—"),
        ("File naming MLME_Assignment_<ID>_<Name>.pdf", "✔", "—", "—"),
        ("Recommended repository structure", "§6 layout", "all listed files present (+ extras)", "—"),
    ],
    "Extras (beyond the brief; do not change the deployed model's output)": [
        ("Latency budget + circuit breaker", "§5.4, Fig. 8", "`serving/model_service.py`", "tests + S7 fault injection"),
        ("Heuristic rule tier (and baseline)", "§3.2, §3.3, §5.4", "`src/train.py fit_heuristic`, `model_service._heuristic`", "S3, S8"),
        ("Anomaly-detection comparison", "§3.3 bullet, Fig. 4", "`src/anomaly.py`",
         f"IForest PR-AUC {an['iforest']['test_pr_auc']:.3f} vs {an['lightgbm']['test_pr_auc']:.3f}; blend w={an['blend']['weight_on_lightgbm_chosen_on_val']}"),
    ],
}

L = ["# Requirements traceability",
     "",
     "Every requirement of the assignment brief (*Design & Build a Mini Production ML System*, Option B), mapped to where it is met. "
     f"Automated evidence: `python -m scripts.validate_system` → **{val['steps_passed']}/{val['steps_total']} steps, "
     f"{val['checks_passed']}/{val['checks_total']} checks passed** (Python {val['python']}). Deployed model: `{meta['model_version']}`.",
     ""]
for section, items in rows.items():
    L += [f"## {section}", "", "| Requirement | Report | Code | Evidence |", "|---|---|---|---|"]
    L += [f"| {a} | {b} | {c} | {d} |" for a, b, c, d in items]
    L.append("")
L += ["## Extras do not change the final output", "",
      "Verified by comparing the commit before the extras (`d48939c`) with the current code on identical inputs:", "",
      "| What was compared | Result |", "|---|---|",
      "| `fraud_pipeline.joblib`, `fallback_logreg.joblib` | byte-identical (same SHA-256) |",
      "| All test metrics of the deployed model, baseline and dummy | identical (PR-AUC, F1, cost, TP/FP/FN, thresholds) |",
      "| Batch CLI on 2,000 unseen rows | identical probabilities (max diff 0.0), decisions, warnings, ids |",
      "| 50 single `/predict` + 200 `/predict/batch` API responses | identical in every field except the version label (date-based → content hash, so identical models now keep one label) |",
      "| 422 error contract | identical |",
      "| `/health` | all original fields unchanged; three fields added (`heuristic_available`, `circuit_breaker`, `latency_budget_ms`) |",
      f"| Normal-path latency (HTTP, interleaved A/B: budget off vs on) | p50 {HO['budget_50ms']['p50_ms'] - HO['no_budget']['p50_ms']:+.1f} ms, p95 {HO['budget_50ms']['p95_ms'] - HO['no_budget']['p95_ms']:+.1f} ms, p99 {HO['budget_50ms']['p99_ms'] - HO['no_budget']['p99_ms']:+.1f} ms; far below the 50 ms SLO |",
      "",
      "The extras only change behaviour when something is wrong (a slow or failed model), plus one additional baseline row "
      "and one additional analysis (anomaly detection) in the report."]
(ROOT / "docs" / "REQUIREMENTS_TRACEABILITY.md").write_text("\n".join(L) + "\n")
print("written docs/REQUIREMENTS_TRACEABILITY.md")
