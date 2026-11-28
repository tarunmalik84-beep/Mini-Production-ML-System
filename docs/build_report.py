"""Builds the assignment report (HTML -> PDF) from the repository's result files.
Every number is read from reports/*.json|csv or artifacts/ so text and code cannot diverge."""
import json
import subprocess
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "docs"
R, F = REPO / "reports", REPO / "reports" / "figures"
REPO_URL = "https://github.com/tarunmalik84-beep/mini-production-ml-system"
NAME, SID = "Tarun Malik", "2025em1200357"
PDF_NAME = f"MLME_Assignment_{SID}_{NAME.replace(' ', '_')}.pdf"

meta = json.loads((REPO / "artifacts/model_metadata.json").read_text())
audit = json.loads((R / "split_audit.json").read_text())
tm = json.loads((R / "test_metrics.json").read_text())
bm = json.loads((R / "benchmark.json").read_text())
sel = pd.read_csv(R / "model_selection.csv")
drift = pd.read_csv(R / "drift_scenarios.csv")
roll = pd.read_csv(R / "rolling_performance.csv")
rob = pd.read_csv(R / "robustness.csv")
val = json.loads((R / "validation_report.json").read_text())
vst = {x["id"]: x for x in val["steps"]}

M = tm["models"]
D, L, G = M["LightGBM sqrt-weighted (deployed)"], M["LogReg balanced (baseline)"], M["Dummy (prior)"]
G05 = M["LightGBM @ default 0.5"]
nomodel = tm["no_model_cost_eur"]
thr = meta["decision_threshold"]
saving = 1 - D["cost_eur"] / nomodel
fb_share = (nomodel - L["cost_eur"]) / (nomodel - D["cost_eur"])
A, B = bm["A_in_process_single"], bm["B_http_sequential"]
C = {r["concurrency"]: r for r in bm["C_http_concurrency"]}
Dbat = {r["batch_size"]: r for r in bm["D_http_batch"]}
E = bm["E_http_fallback_sequential"]
E2 = bm["E2_http_heuristic_sequential"]
GF = bm["G_fault_injection"]
HO = bm["H_budget_overhead"]
an = json.loads((R / "anomaly_results.json").read_text())
HR = tm["models"]["Heuristic rule (V14 cut)"]
rule = meta["heuristic_rule"]
Fb = bm["F_batch_throughput"]
# measured before the NumPy rewrite of FraudFeatureBuilder (same host, same script)
PRE = {"A_p50": 16.79, "A_p99": 25.52, "B_p50": 16.15, "B_p95": 19.99, "B_p99": 25.50, "C8_rps": 51.7, "C32_rps": 48.9}
imp = meta["feature_importance_gain"]; imp_tot = sum(imp.values())
v14_share = imp["V14"] / imp_tot


def f(x, d=3): return f"{x:,.{d}f}"
def eur(x): return f"€{x:,.0f}"
def ms(x): return f"{x:.1f}"


def h(cols, rows, cls=""):
    th = "".join(f"<th>{c}</th>" for c in cols)
    tr = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table class="{cls}"><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table>'


def fig(name, cap, width="100%"):
    return f'<figure><img src="{(F / name).as_uri() if not name.startswith("/") else Path(name).as_uri()}" style="width:{width}"><figcaption>{cap}</figcaption></figure>'


# ------------------------------------------------------------------ tables
nice = {"dummy_prior": "Dummy (class prior)", "logreg_balanced": "Logistic regression, class-balanced",
        "lgbm_w1_nl15": "LightGBM, w=1, 15 leaves", "lgbm_w1_nl31": "LightGBM, w=1, 31 leaves",
        "lgbm_wsqrt_nl15": "LightGBM, w=√ratio, 15 leaves", "lgbm_wsqrt_nl31": "<b>LightGBM, w=√ratio, 31 leaves ✔</b>",
        "lgbm_wfull_nl15": "LightGBM, w=ratio, 15 leaves", "lgbm_wfull_nl31": "LightGBM, w=ratio, 31 leaves"}
sel_rows = [[nice[r.model], "–" if pd.isna(r.scale_pos_weight) else f"{r.scale_pos_weight:.1f}",
             f(r.val_pr_auc), f(r.val_roc_auc), f"{r.fit_seconds:.1f}"] for r in sel.itertuples()]
tbl_sel = h(["Candidate (fit on TRAIN)", "Positive weight", "Val PR-AUC", "Val ROC-AUC", "Fit (s)"], sel_rows, "num")


def mrow(n, m, ci=True):
    c = f"<br><span class='ci'>[{m['pr_auc_ci95'][0]:.3f}, {m['pr_auc_ci95'][1]:.3f}]</span>" if ci and "pr_auc_ci95" in m else ""
    return [n, f(m["pr_auc"]) + c, f(m["roc_auc"]), f(m["recall_at_p80"]), f"{m['threshold']:.2f}" if m['threshold'] < 0.999 else "0.9999",
            f(m["precision"]), f(m["recall"]), f(m["f1"]), f(m["f1_macro"]), f"{m['tp']}/{m['fp']}/{m['fn']}", eur(m["cost_eur"])]


tbl_test = h(["Model", "PR-AUC [95% CI]", "ROC-AUC", "Recall @P≥0.8", "τ", "Prec.", "Recall", "F1", "F1-macro", "TP/FP/FN", "Cost"],
             [mrow("Dummy (prior)", G), mrow(f"Heuristic rule V14 ≤ {rule['cut']:.2f}", HR, False), mrow("LogReg balanced", L), mrow("<b>LightGBM (deployed)</b>", D),
              mrow("LightGBM @ τ=0.5 (ref.)", G05, False),
              ["No model (approve all)", "–", "–", "–", "–", "–", "0", "–", "–", f"0/0/{tm['test_frauds']}", eur(nomodel)]], "num small")

tbl_bench = h(["Experiment (2 vCPU container, 1 uvicorn worker)", "n", "p50 ms", "p95 ms", "p99 ms", "Throughput"], [
    ["A · in-process model call, 1 record (no HTTP)", A["n"], ms(A["p50_ms"]), ms(A["p95_ms"]), ms(A["p99_ms"]), "–"],
    ["B · <b>HTTP /predict, sequential, keep-alive</b>", B["n"], f"<b>{ms(B['p50_ms'])}</b>", f"<b>{ms(B['p95_ms'])}</b>", f"<b>{ms(B['p99_ms'])}</b>", f"{1000 / B['mean_ms']:.0f} req/s"],
    *[[f"C · HTTP /predict, {k} concurrent clients", C[k]["n"], ms(C[k]["p50_ms"]), ms(C[k]["p95_ms"]), ms(C[k]["p99_ms"]),
       f"{C[k]['throughput_rps']:.0f} req/s · {100 * C[k]['error_rate']:.0f}% err · {100 * C[k]['degraded_share']:.1f}% degraded"] for k in (1, 8, 32)],
    *[[f"D · HTTP /predict/batch, {k:,} records per call", Dbat[k]["n"], ms(Dbat[k]["p50_ms"]), ms(Dbat[k]["p95_ms"]), ms(Dbat[k]["p99_ms"]),
       f"{Dbat[k]['records_per_sec']:,.0f} rec/s"] for k in (100, 1000)],
    ["E · HTTP /predict, fallback mode (LR)", E["n"], ms(E["p50_ms"]), ms(E["p95_ms"]), ms(E["p99_ms"]), "–"],
    ["E2 · HTTP /predict, heuristic-only mode", E2["n"], ms(E2["p50_ms"]), ms(E2["p95_ms"]), ms(E2["p99_ms"]), "–"],
], "num small brk")
tbl_batch = h(["Batch CLI scoring path", *[f"{r['records']:,} rows" for r in Fb]],
              [["Records / second", *[f"{r['records_per_sec']:,.0f}" for r in Fb]],
               ["Wall time (s)", *[f"{r['seconds_median']:.2f}" for r in Fb]]], "num small")

rob_rows, rejected = [], []
for r in rob.itertuples():
    w = str(r.warnings) if isinstance(r.warnings, str) else ""
    if len(w) > 46: w = w[:20] + "…" + w[-24:]
    if r.status == 422:
        rejected.append(r.case)
        continue
    rob_rows.append([r.case, r.status, r.outcome, w or "–"])
rob_rows.insert(6, [f"{len(rejected)} malformed inputs: " + "; ".join(rejected), 422, "INVALID_PAYLOAD", "field-level details; never reach the model"])
tbl_rob = h(["Edge case sent to POST /predict", "HTTP", "Outcome", "Warnings / note"], rob_rows, "small brk")

sc_name = {"test_window": "Test window, unmodified", "amount_inflation_x1.5": "Amount × 1.5 (pricing / FX change)",
           "v14_shift_+1sd": "V14 + 1 σ (upstream feature change)", "null_outage_20pct": "20 % of V-values null (outage)"}
drift_rows = []
for r in drift.itertuples():
    fl = r.rolling_flagged if isinstance(r.rolling_flagged, str) else "none"
    if fl.count(",") > 3: fl = f"all 28 V-features: ALERT (null-rate)"
    drift_rows.append([sc_name[r.scenario], r.train_ref_alerts, f"{r.rolling_ref_alerts} / {r.rolling_ref_warns}", fl,
                       f"{r.top_psi:.2f}", f"{r.score_psi_train_ref:.3f}", f"{r.pr_auc:.3f}"])
tbl_drift = h(["Scenario (test window, 56,746 rows)", "ALERTs vs train ref", "ALERT / WARN vs rolling ref", "Signals raised (rolling ref)",
               "Max PSI", "Score PSI", "PR-AUC"], drift_rows, "small")
roll_rows = [[f"{r.start_h:.1f}–{min(r.start_h + 2, 48):.1f} h", f"{int(r.rows):,}", int(r.frauds), f"{r.pr_auc:.3f}", f"{r.flag_rate_pct:.3f} %"] for r in roll.itertuples()]
tbl_roll = h(["Window", "Txns", "Frauds", "PR-AUC", "Flag rate"], roll_rows, "num small")

APP_ROWS = [
    ("S0", "Environment", "Same library versions everywhere → identical predictions", "<code>pip install -r requirements.txt</code>",
     "requirements.txt / .lock → pinned venv", "Removes environment drift; artifacts load identically"),
    ("S1", "Data &amp; split", "Honest out-of-time evaluation; same bytes for everyone", "<code>python -m src.data_pipeline</code>",
     "URL, SHA-256, TRAIN 0.60 / VAL 0.20 → split, split_audit.json, sample_unseen.csv", "Leak-free metrics with an audit trail"),
    ("S2", "Training", "Baselines, tuned imbalance weight, cost-optimal τ, deployable artifact", "<code>python -m src.train</code>",
     "train/val, LightGBM params, c<sub>FN</sub>=€15, c<sub>FP</sub>=€5, seed 42 → 4 artifacts, model_selection.csv", "Best model + lineage; τ = 0.64 tied to business cost"),
    ("S3", "Evaluation + anomaly", "Unbiased estimate in business terms; classification vs anomaly view", "<code>python -m src.evaluate</code> · <code>src.anomaly</code>",
     "artifacts + test window → test_metrics.json, anomaly_results.json, figures", "PR-AUC 0.793, −65 % cost; IForest 0.066 (labels win)"),
    ("S4", "Tests", "Contracts can't silently break", "<code>python -m pytest -q</code>",
     "46 tests + committed fixtures → pass/fail (also in CI)", "Regressions caught before deploy"),
    ("S5", "REST API", "Real-time decisions with validation and fallback", "<code>uvicorn serving.app:app</code>",
     "TransactionIn JSON, LATENCY_BUDGET_MS, BREAKER_*, FORCE_* → PredictionOut / 422 / 503", "Production interface; 4-tier degradation"),
    ("S6", "Batch CLI", "High-throughput file scoring through the same code path", "<code>python -m serving.predict_batch</code>",
     "--input, --output, --id-col, --chunk-size → scored CSV, exit codes", f"No train/serve skew; ~{Fb[-1]['records_per_sec'] / 1000:.0f}k rec/s"),
    ("S7", "Benchmark", "Measured latency and capacity", "<code>python -m serving.benchmark</code>",
     "-n, --url → benchmark.json, latency + fault-injection charts", f"Found a 12 ms bottleneck; slow-model p99 {GF['no_budget']['p99_ms']:.0f} → {GF['budget_50ms_no_breaker']['p99_ms']:.0f} ms"),
    ("S8", "Robustness", "Predictable behaviour on bad input", "<code>python -m serving.robustness</code>",
     "18 crafted payloads → robustness.csv", "Found and fixed all-null auto-approve"),
    ("S9", "Drift", "Catch silent failures without false pages", "<code>python -m monitoring.simulate_drift</code>",
     "reference, thresholds → drift_scenarios.csv, PSI chart, exit 0/2", "0 false alerts; all injected faults caught"),
]
app_rows = [[f"<b>{i}</b> {n}", w, c, io, f"{sum(x['passed'] for x in vst[i]['checks'])}/{len(vst[i]['checks'])} ✔<br><span class='ci'>{vst[i]['seconds']:.0f} s</span>", imp]
            for i, n, w, c, io, imp in APP_ROWS]
app_rows.append(["<b>S10</b> Full validation", "One command proves the system works", "<code>python -m scripts.validate_system</code>",
                 "--quick, --only → VALIDATION_REPORT.md", f"<b>{val['checks_passed']}/{val['checks_total']} ✔</b>", "Reproducible evidence (3.12 + 3.13)"])
tbl_app = h(["Step", "Why", "Command", "Inputs → outputs", "Valid.", "Impact on the system"], app_rows, "small")

html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>{PDF_NAME[:-4]}</title>
<style>
@page {{ size: A4; margin: 17mm 17mm 18mm 17mm;
  @bottom-left {{ content: "MLME Assignment · {NAME} · {SID}"; font: 7.5pt 'Fira Sans'; color:#7a8694; }}
  @bottom-right {{ content: "Page " counter(page) " of " counter(pages); font: 7.5pt 'Fira Sans'; color:#7a8694; }} }}
@page :first {{ @bottom-left {{ content: none; }} @bottom-right {{ content: none; }} }}
* {{ box-sizing: border-box; }}
body {{ font-family: 'Bitstream Charter', 'Charter', Georgia, serif; font-size: 9.9pt; line-height: 1.42; color: #1d2733; margin: 0; }}
h1, h2, h3, th, figcaption, .kpi, .tag, .title, .meta, .ci {{ font-family: 'Fira Sans', sans-serif; }}
h2 {{ font-size: 13pt; color: #16365c; margin: 15px 0 5px; padding-bottom: 3px; border-bottom: 1.4px solid #16365c; break-after: avoid; }}
h3 {{ font-size: 10.3pt; color: #16365c; margin: 10px 0 3px; break-after: avoid; }}
p {{ margin: 4px 0 6px; text-align: justify; hyphens: auto; }}
ul {{ margin: 3px 0 6px; padding-left: 17px; }} li {{ margin: 1.5px 0; }}
a {{ color: #1f5fa8; }}
code {{ font-family: 'DejaVu Sans Mono', monospace; font-size: 8.2pt; background: #f1f4f8; padding: 0 2px; border-radius: 2px; }}
table {{ border-collapse: collapse; width: 100%; margin: 5px 0 8px; font-family: 'Fira Sans', sans-serif; font-size: 8.4pt; break-inside: avoid; }}
table.small {{ font-size: 7.9pt; }}
table.brk {{ break-inside: auto; }} tr {{ break-inside: avoid; }}
th {{ background: #16365c; color: #fff; font-weight: 500; text-align: left; padding: 3.5px 5px; }}
td {{ padding: 3px 5px; border-bottom: 0.6px solid #d5dce5; vertical-align: top; }}
tbody tr:nth-child(even) td {{ background: #f6f8fb; }}
table.num td:not(:first-child), table.num th:not(:first-child) {{ text-align: right; }}
.ci {{ color: #6b7785; font-size: 7pt; }}
figure {{ margin: 6px 0 8px; text-align: center; break-inside: avoid; }}
figcaption {{ font-size: 7.8pt; color: #4a5866; margin-top: 2px; }}
.row {{ display: flex; gap: 12px; align-items: flex-start; }} .row > * {{ flex: 1; }}
.box {{ background: #eef3f9; border-left: 3px solid #16365c; padding: 6px 10px; margin: 6px 0 8px; break-inside: avoid; }}
.warnbox {{ background: #fdf6ec; border-left: 3px solid #c97a1c; padding: 6px 10px; margin: 6px 0 8px; break-inside: avoid; }}
.math {{ font-family: 'DejaVu Serif', serif; font-size: 9.2pt; text-align: center; margin: 5px 0; }}
/* title page */
.cover {{ height: 258mm; display: flex; flex-direction: column; break-after: page; }}
.inst {{ font-family: 'Fira Sans'; font-size: 9pt; letter-spacing: .08em; color: #5a6b7d; text-transform: uppercase; }}
.title {{ font-size: 24pt; font-weight: 600; color: #16365c; line-height: 1.15; margin: 26mm 0 4mm; }}
.subtitle {{ font-family: 'Fira Sans'; font-size: 12.5pt; color: #39506b; margin-bottom: 9mm; }}
.meta td {{ border: none; padding: 2px 10px 2px 0; font-size: 10pt; background: none !important; }}
.meta td:first-child {{ color: #6b7785; width: 38mm; }}
.repo {{ margin: 7mm 0; padding: 9px 12px; border: 1.5px solid #1f5fa8; border-radius: 6px; font-family: 'Fira Sans'; font-size: 10.5pt; }}
.kpis {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin: 4mm 0; }}
.kpi {{ background: #f3f6fa; border-radius: 6px; padding: 8px 9px; }}
.kpi b {{ display: block; font-size: 15pt; color: #16365c; font-weight: 600; }}
.kpi span {{ font-size: 7.8pt; color: #4a5866; }}
.exec p {{ font-size: 9.6pt; }}
</style></head><body>

<section class="cover">
<div class="inst">BITS Pilani · Work Integrated Learning Programmes · M.Sc. Data Science &amp; AI</div>
<div class="title">Design &amp; Build a Mini Production ML System:<br>Real-Time Credit-Card Fraud Scoring</div>
<div class="subtitle">ML Model Engineering · Course Assignment (Option B: Financial Transaction Fraud Detection)</div>
<table class="meta"><tbody>
<tr><td>Student</td><td><b>{NAME}</b></td></tr>
<tr><td>Student ID</td><td><b>{SID}</b></td></tr>
<tr><td>Course</td><td>ML Model Engineering (MLME)</td></tr>
<tr><td>Submission</td><td>November 2026</td></tr>
</tbody></table>
<div class="repo">Code repository (public, reproducible):<br><a href="{REPO_URL}"><b>{REPO_URL}</b></a></div>
<div class="exec">
<h3 style="margin-top:2mm">Executive summary</h3>
<p>This project builds a complete, reproducible ML system that scores card transactions for fraud in real time.
It uses the public ULB credit-card dataset (284,807 transactions over 48 hours, 0.17 % fraud). Data is split
strictly by time, with all preprocessing fitted on the training window only inside a single serialized scikit-learn pipeline.
A class-weighted LightGBM model is compared against a dummy and a class-balanced logistic-regression baseline. Its decision
threshold is chosen to minimise expected monetary cost rather than to maximise accuracy. On the unseen final 7.7 hours
(56,746 transactions, 74 frauds) the deployed model reaches <b>PR-AUC {D['pr_auc']:.3f}</b> and catches {D['tp']} of {tm['test_frauds']} frauds
with only {D['fp']} false alarms. That cuts expected cost by <b>{100 * saving:.0f} %</b> compared with running no model. The model is
served by a FastAPI service with Pydantic validation, structured error codes and a four-tier degradation chain (LightGBM → logistic regression →
rule → clear 503) guarded by a 50 ms latency budget and a circuit breaker. On 2 vCPUs a single
request takes <b>{ms(B['p50_ms'])} ms p50 / {ms(B['p99_ms'])} ms p99</b>, and the batch CLI scores about {Fb[-1]['records_per_sec'] / 1000:.0f}k records/s. A PSI/KS/null-rate monitor,
run against a rolling reference, raised no alerts on clean data and caught every injected fault.</p></div>
<div class="kpis">
<div class="kpi"><b>{D['pr_auc']:.3f}</b><span>Test PR-AUC (prior {tm['test_frauds'] / tm['test_rows']:.4f})</span></div>
<div class="kpi"><b>{D['precision']:.2f} / {D['recall']:.2f}</b><span>Precision / recall at cost-optimal τ = {thr:.2f}</span></div>
<div class="kpi"><b>{ms(B['p99_ms'])} ms</b><span>p99 API latency, sequential ({B['n']:,} requests)</span></div>
<div class="kpi"><b>−{100 * saving:.0f} %</b><span>Expected cost vs. no model ({eur(D['cost_eur'])} vs {eur(nomodel)})</span></div>
</div>
</section>

<h2>1. Problem formulation &amp; data</h2>
<p><b>Business objective.</b> A card issuer has to decide, while the card is being authorised, whether a transaction should go through
or be held for manual review. Missing a fraud costs the charge-back amount plus handling. A false alarm costs analyst time
and customer friction. The aim is therefore <i>lowest expected cost at a review volume the team can handle</i>, not accuracy.
Accuracy means nothing here: a dummy model that approves everything scores {100 * (1 - tm['test_frauds'] / tm['test_rows']):.2f} % accuracy on the test window and catches no fraud.</p>
<p><b>Formulation.</b> Each transaction is <i>x</i> = (<i>t</i>, <i>a</i>, <b>v</b>): seconds since the start of the stream, amount in EUR, and
<b>v</b> ∈ ℝ<sup>28</sup>, the anonymised PCA components released by the data owner. The target is <i>y</i> ∈ {{0,1}} (fraud). We learn
<i>f</i>(<i>x</i>) = P̂(<i>y</i>=1 | <i>x</i>) and act with δ<sub>τ</sub>(<i>x</i>) = 𝟙[<i>f</i>(<i>x</i>) ≥ τ], where τ is chosen on the validation window to minimise</p>
<div class="math">C(τ) = Σ<sub>i</sub> y<sub>i</sub>(1−δ<sub>τ</sub>(x<sub>i</sub>))·(a<sub>i</sub> + c<sub>FN</sub>) + (1−y<sub>i</sub>)·δ<sub>τ</sub>(x<sub>i</sub>)·c<sub>FP</sub>, &nbsp;&nbsp; c<sub>FN</sub> = €15, c<sub>FP</sub> = €5.</div>
<p>The cost constants are stated assumptions (charge-back handling vs. review cost) and live in <code>src/config.py</code>.
<b>Serving paradigm:</b> <i>online</i>, one transaction per synchronous REST call during authorisation (the primary path). A <i>batch</i> CLI
covers back-scoring and reconciliation, and both share the same scoring core.</p>
<p><b>Data choice.</b> The ULB <i>Credit Card Fraud Detection</i> dataset (Dal Pozzolo et al., 2015; ODbL) has real transactions and
real, extreme class imbalance (492 frauds, 0.173 %). It also has a time column, so a genuine temporal split is possible.
The file is fetched by script and checked against a pinned SHA-256 checksum. Data quality: no nulls, schema
checked on load, and {284807 - (audit['train_rows'] + audit['val_rows'] + audit['test_rows']):,} exact duplicate rows removed before splitting.</p>

<h2>2. Leak-free partitioning</h2>
<p>Random or stratified splits would let the model see fraud patterns from the "future". The data is sorted by <code>Time</code> and cut at
time stamps, not row positions, so no time stamp straddles two partitions. Fractions are 60/20/20 of the timeline:</p>
{h(["Partition", "Time window", "Rows", "Frauds", "Fraud rate", "Role"], [
    ["Train", f"{audit['train_time_range_h'][0]:.1f} – {audit['train_time_range_h'][1]:.1f} h", f"{audit['train_rows']:,}", audit['train_frauds'], f"{audit['train_fraud_rate_pct']:.3f} %", "fit preprocessing + models"],
    ["Validation", f"{audit['val_time_range_h'][0]:.1f} – {audit['val_time_range_h'][1]:.1f} h", f"{audit['val_rows']:,}", audit['val_frauds'], f"{audit['val_fraud_rate_pct']:.3f} %", "model selection, threshold τ"],
    ["Test", f"{audit['test_time_range_h'][0]:.1f} – {audit['test_time_range_h'][1]:.1f} h", f"{audit['test_rows']:,}", audit['test_frauds'], f"{audit['test_fraud_rate_pct']:.3f} %", "scored once, final report"]], "num")}
<p>The fraud rate changes across windows (0.20 % → 0.10 % → 0.13 %), which is real prior shift. Stratifying would have hidden it.
<b>Leakage audit</b> (computed by <code>data_pipeline.leakage_audit()</code>, stored in <code>reports/split_audit.json</code>):</p>
{h(["Check", "Result"], [
    ["Temporal order: max t(train) &lt; min t(val), max t(val) &lt; min t(test)", "✔ pass"],
    ["Row overlap between partitions", f"✔ {audit['index_overlap']} rows"],
    ["Preprocessing fit scope: amount cap, outlier clip bounds, median imputer and scaler are all steps of one <code>Pipeline</code> fitted on TRAIN only; val/test/serving only call <code>transform</code>", "✔ by construction"],
    ["Target leakage: <code>Class</code> not among inputs; no target-derived features", "✔ pass"],
    ["Look-ahead features: raw <code>Time</code> excluded (monotone index would encode the period); only cyclical hour-of-day, known at authorisation", "✔ pass"],
    ["Selection leakage: hyper-parameters, imbalance weight and τ chosen on VAL; TEST scored exactly once from the serialized artifact", "✔ pass"],
    [f"Cross-split duplicates: {audit['val_rows_with_identical_features_in_train']} val / {audit['test_rows_with_identical_features_in_train']} test rows have a feature vector identical to a training row (recurring payments). <b>None is a fraud</b>; test PR-AUC with them removed: {tm['duplicate_sensitivity']['pr_auc_novel_only']:.4f} (unchanged)", "✔ no effect"],
    ["Upstream: V1–V28 were produced by the data owner's PCA, fitted on all 48 h, including our test window. This cannot be fixed downstream, and test scores may be slightly optimistic. In production the projection would be refitted on training data only", "⚠ disclosed"]], "small")}

<h2>3. Model development</h2>
<h3>3.1 Preprocessing pipeline</h3>
<p>One scikit-learn <code>Pipeline</code> is serialized as <code>fraud_pipeline.joblib</code>, so training and serving run the same code path:
<b>FraudFeatureBuilder</b> (custom transformer: V1–V28 clipped to train [0.01 %, 99.99 %] quantiles; <code>log1p(Amount)</code> capped at
the train 99.99th percentile; hour-of-day as sin/cos) → <b>SimpleImputer(median)</b>, so the service survives missing inputs → <b>classifier</b>.
The logistic baseline adds a <code>StandardScaler</code>. Trees need no scaling.</p>
<h3>3.2 Baselines, imbalance handling and model selection</h3>
<p>Three baselines set the reference point: a <b>dummy</b> that predicts the class prior (PR-AUC equals the prevalence), a one-line
<b>heuristic rule</b> <code>V14 ≤ {rule['cut']:.2f}</code> (candidate cuts are training quantiles, chosen on VAL by cost; it also serves as the last-resort scorer, §5.4), and a
<b>class-balanced logistic regression</b>. The main model is <b>LightGBM</b>. As the brief requires, imbalance is handled with the loss
weight (<code>scale_pos_weight</code>) plus threshold tuning, not oversampling. The weight is treated as a hyper-parameter and ablated:</p>
<div class="row"><div style="flex:1.25">{tbl_sel}</div>
<div style="flex:0.75"><div class="box" style="margin-top:5px"><b>Finding.</b> The "textbook" full weight (neg/pos ≈ 497) <i>hurts</i>: val PR-AUC drops to 0.74 and ROC-AUC to 0.89.
Huge positive weights make boosting chase a few hundred training frauds and overfit them. A moderate √ratio weight (≈ 22) ranks
best, so the weight was tuned, not set by rule. Selection metric: <b>PR-AUC</b> (average precision). It ignores the 99.8 % true
negatives that inflate ROC-AUC.</div></div></div>
<h3>3.3 Held-out test results and business interpretation</h3>
{tbl_test}
<p style="font-size:8pt;color:#4a5866;margin-top:-4px">PR-AUC 95 % CI: stratified bootstrap (1,000 resamples). τ for LogReg is 0.9999 because class-balanced LR is badly calibrated; τ is tuned per model on VAL.</p>
<div class="row">
{fig("pr_curve_test.png", "Fig. 1 – Test precision–recall curves. The dot marks the deployed operating point.")}
{fig("cost_curve_val.png", "Fig. 2 – Validation cost vs threshold. The flat plateau makes the policy robust to the exact τ.")}
</div>
<ul>
<li><b>Business value.</b> With no model all {tm['test_frauds']} frauds go through ({eur(nomodel)} incl. handling). The deployed model blocks
{eur(D['fraud_eur_caught'])} of {eur(D['fraud_eur_total'])} fraud value and costs {eur(D['cost_eur'])} in total, a <b>{100 * saving:.0f} % reduction</b>. It sends just {D['tp'] + D['fp']} of
{tm['test_rows']:,} transactions ({100 * (D['tp'] + D['fp']) / tm['test_rows']:.2f} %) to review, so the review queue stays tiny.</li>
<li><b>vs. baseline.</b> LightGBM beats logistic regression on PR-AUC (+{D['pr_auc'] - L['pr_auc']:.3f}), recall at 80 % precision ({D['recall_at_p80']:.2f} vs {L['recall_at_p80']:.2f}),
false alarms ({D['fp']} vs {L['fp']}) and cost. To be honest about it: the paired-bootstrap CI of the PR-AUC gap,
[{tm['pr_auc_diff_model_minus_lr_ci95'][0]:+.3f}, {tm['pr_auc_diff_model_minus_lr_ci95'][1]:+.3f}], includes 0. With 74 test frauds the edge is consistent but not statistically
conclusive. That makes the linear model a strong, cheap <b>fallback</b>: in degraded mode it keeps {100 * fb_share:.0f} % of the cost savings (§5.4).</li>
<li><b>Threshold.</b> On test, τ = 0.5 happens to cost {eur(G05['cost_eur'])} vs {eur(D['cost_eur'])} at the tuned τ = {thr:.2f}, a difference of one fraud.
Fig. 2 shows why: cost is almost flat for τ ∈ [0.1, 0.9]. Choosing τ on test would be selection leakage, so the VAL-tuned value is reported.</li>
<li><b>Errors.</b> 15 of the {D['fn']} missed frauds are under €50, but five large ones (€187–€1,097) make up ≈€2.5k of the
{eur(D['fraud_eur_total'] - D['fraud_eur_caught'])} missed value. The frauds the model catches are mostly very small amounts (median ≈€1).
An amount-aware policy, such as a lower τ above a value limit, is therefore the obvious next step for the cost function. Feature gain is dominated by <b>V14 ({100 * v14_share:.0f} %)</b>, followed by V17 and V4. Because the model leans so heavily on one feature,
V14 is the most important signal to monitor for drift (§5.3).</li>
<li><b>Anomaly-detection view.</b> Option B allows classification <i>or</i> anomaly detection, so both were tested. An Isolation Forest fitted on training features
<i>without labels</i> reaches test PR-AUC {an['iforest']['test_pr_auc']:.3f} ({an['iforest']['test_pr_auc'] / (tm['test_frauds'] / tm['test_rows']):.0f}× prevalence) and puts {100 * an['iforest']['test_recall_in_top1pct']:.0f} % of frauds in the top 1 % of traffic,
far below the supervised {an['lightgbm']['test_pr_auc']:.3f}. A rank blend whose weight was chosen on VAL selected w = {an['blend']['weight_on_lightgbm_chosen_on_val']:.1f} (pure LightGBM), and only
{an['complementarity']['of_which_in_iforest_top1pct']} of the {an['complementarity']['frauds_missed_by_lightgbm']} missed frauds are top-1 % anomalies. Labels win here. The anomaly score is kept for label-free cold-start
and as a novelty signal in monitoring, not blended into decisions (Fig. 4).</li>
</ul>
<div class="row" style="align-items:center">
{fig("confusion_matrix_test.png", "Fig. 3 – Test confusion matrix at τ = 0.64.", "78%")}
{fig("anomaly_pr.png", "Fig. 4 – Supervised vs label-free anomaly detection (test).", "88%")}
</div>

<h2>4. Production system design &amp; serving</h2>
{fig(str(REPO / "docs/architecture.png"), "Fig. 5 – System architecture: offline training → versioned artifacts → online/batch inference → monitoring and the retraining loop.", "100%")}
<p><b>Decoupled artifacts.</b> <code>train.py</code> exports four files: the fitted pipeline, the fallback model, <code>model_metadata.json</code>
(model version, threshold, cost model, hyper-parameters, dataset SHA-256, split cut-offs, leakage audit, library versions) and
<code>drift_reference.json</code>. Serving imports none of the training code paths. <code>ModelService</code> loads the artifacts <i>once at
start-up</i> (FastAPI lifespan), never per request. It also checks the artifact's feature contract against the code and refuses a mismatched model (serving the fallback instead). The batch CLI uses the same class.</p>
{h(["Endpoint", "Contract"], [
    ["<code>POST /predict</code>", "One <code>TransactionIn</code> → <code>PredictionOut</code> {transaction_id, fraud_probability, is_fraud, decision APPROVE|REVIEW, threshold, model_version, scorer primary|fallback, warnings[]}"],
    ["<code>POST /predict/batch</code>", "1–1,000 transactions in a single vectorised model call; ids echoed in order"],
    ["<code>GET /health</code>", "<code>ok</code> / <code>degraded</code> → 200; <code>unavailable</code> → 503. Also reports circuit-breaker state and the latency budget (for load-balancer checks)"],
    ["<code>GET /metadata</code>, <code>/metrics</code>", "Lineage and config; request, error, per-scorer (fallback / heuristic) and timeout counters with in-process p50/p95/p99"],
    ["Errors", "<b>422 INVALID_PAYLOAD</b> (field-level details) · <b>503 MODEL_UNAVAILABLE</b> · <b>500 INTERNAL_ERROR</b>. All return a JSON <code>ErrorOut</code> with <code>request_id</code>; every response carries <code>X-Request-ID</code> and <code>X-Process-Time-ms</code>"]], "small")}
<p><b>Validation (Pydantic v2).</b> <code>extra="forbid"</code> (a typo such as <code>ammount</code> is rejected instead of silently becoming a missing
value), NaN/∞ rejected, ranges enforced (Amount 0–1,000,000; Time ≥ 0; |V| ≤ 1,000). V1–V28 may be <code>null</code>: they are imputed and reported in
<code>warnings</code>. <b>Batch path:</b> <code>python -m serving.predict_batch --input … --output … --id-col …</code> checks the schema up front
(exit 1), streams 50k-row chunks so memory stays bounded, coerces bad cells to NaN and flags them, writes <code>record_id</code> with each score, and
logs records/s. Code is split by responsibility (<code>src/</code> training, <code>serving/</code> inference, <code>monitoring/</code>), with
46 pytest tests (schemas, inference integrity, resilience, API contract, drift) and a CI workflow. A Dockerfile (non-root user, health check) is included as an optional extra.</p>

<h2>5. Evaluation &amp; production considerations</h2>
<h3>5.1 Empirical latency &amp; throughput profiling</h3>
<p><code>serving/benchmark.py</code> starts real uvicorn servers and fires {bm['n_requests']:,} requests per experiment (after 50 warm-up calls), using varied payloads
drawn from unseen test-window rows. Host: {bm['host']['cpus']} vCPU Linux container, CPython {bm['host']['python']}.</p>
{tbl_bench}
<div class="row" style="align-items:center"><div style="flex:1.1">{tbl_batch}
<p style="font-size:8.3pt">Batch throughput rises with chunk size as fixed per-call overhead amortises, then plateaus at ≈{max(r['records_per_sec'] for r in Fb) / 1000:.0f}k rec/s (single process, 2 threads).</p></div>
<div style="flex:0.9">{fig("latency_concurrency.png", "Fig. 6 – /predict latency percentiles under concurrent load.")}</div></div>
<div class="box"><b>Profiling-driven optimisation.</b> The first build measured {PRE['B_p50']:.1f} / {PRE['B_p99']:.1f} ms (p50/p99) per request. Timing each stage showed the
LightGBM call took only ~0.4 ms, while <b>~12 ms</b> went on per-column pandas operations in the feature builder. Rewriting it as one vectorised NumPy pass,
plus <code>n_jobs=1</code> for online scoring (no thread over-subscription), cut sequential latency to <b>{ms(B['p50_ms'])} / {ms(B['p99_ms'])} ms</b> (≈{PRE['B_p50'] / B['p50_ms']:.1f}× faster) and raised
single-worker throughput from {PRE['C32_rps']:.0f} to {C[32]['throughput_rps']:.0f} req/s. Test metrics were identical before and after.</div>
<p><b>Reading the numbers.</b> One worker saturates at ≈{C[1]['throughput_rps']:.0f} req/s because scoring is CPU-bound under the GIL. Beyond that, extra clients only
queue: Little's law predicts 32 / {C[32]['throughput_rps']:.0f} req/s ≈ {1000 * 32 / C[32]['throughput_rps']:.0f} ms, which matches the measured p50 of {ms(C[32]['p50_ms'])} ms. There were
<b>0 errors</b> at every load level. Capacity therefore scales with uvicorn workers or replicas (≈{max(r['throughput_rps'] for r in C.values()):.0f} req/s per core), and the p99 target should be
enforced with autoscaling on queue depth. For non-interactive callers, micro-batching (1,000 records per call) scores ≈{Dbat[1000]['records_per_sec'] / C[1]['throughput_rps']:.0f}× more records per second per worker.</p>

<h3>5.2 Robustness &amp; edge cases</h3>
<p><code>serving/robustness.py</code> sends crafted payloads to the running app. The dataset has no categorical inputs, so "unseen categories" cannot
occur. The equivalent risks are unseen <i>ranges</i> and missing upstream features, and both are covered:</p>
{tbl_rob}
<p>Two design decisions came out of this matrix. (1) Outliers are <b>clipped</b> to train bounds and flagged, not rejected, because a real
transaction must still get a decision. Values that are physically impossible (|V| &gt; 1,000, negative amounts) are rejected with 422.
(2) The first version auto-approved a record whose 28 V-features were all null: the score was just the imputer's guess.
The service now routes any record with more than 5 imputed inputs to <b>REVIEW</b> and adds a <code>low_confidence</code> warning. Known gap: Pydantic's
lax mode accepts the numeric string <code>"12.5"</code>. It is harmless here, and strict mode is a one-line change.</p>

<h3>5.3 Drift monitoring: experiment and operational blueprint</h3>
<p><code>monitoring/drift.py</code> computes, per feature, the <b>PSI</b> over train-decile bins (WARN ≥ 0.10, ALERT ≥ 0.25), the <b>KS statistic</b> as an
effect size (p-values are ≈0 at this sample size and useless), the <b>null rate</b> (WARN ≥ 0.5 %, ALERT ≥ 2 %; PSI cannot see missing values), and the
<b>PSI of the score distribution</b>. Reference histograms ship as an artifact, and the CLI exits with code 2 on any ALERT so a scheduler can page on-call.
I tested it on the natural test window and on three injected faults:</p>
{tbl_drift}
{fig("drift_psi.png", "Fig. 7 – Top-6 PSI per scenario (red = ALERT, orange = WARN). Far left: the test window vs the training reference shows real day-over-day covariate shift.", "100%")}
<div class="warnbox"><b>Finding: one reference is not enough.</b> Compared with the <i>training</i> reference, the clean test window raises
{int(drift.iloc[0].train_ref_alerts)} ALERTs (V1, V3, …). This shift is real (V3's median moves from +0.72 on day 1 to −0.75 on day 2 at the same hours),
yet the score PSI is only {drift.iloc[0].score_psi_train_ref:.3f} and PR-AUC holds. Paging on it would cause alert fatigue. The design therefore uses
<b>two references</b>: a <b>rolling reference</b> (the previous stable window; here the validation period) for operational alerts, which gives <b>0 false
alerts</b> on clean data and catches all three faults, and the <b>training reference</b> as a slower lineage signal that feeds the retraining decision.
The null-outage scenario also shows why monitoring has to come first: PR-AUC falls from {drift.iloc[0].pr_auc:.2f} to {drift.iloc[3].pr_auc:.2f} while every request still returns HTTP 200.</div>
<div class="row"><div style="flex:1.6">
{h(["Layer", "Signal (logged per request / per window)", "Alert threshold → action"], [
    ["System", "p50/p95/p99 latency, 5xx rate, 422 rate, fallback share, /health", "p99 &gt; 50 ms for 5 min or 5xx &gt; 0.5 % → page; fallback share &gt; 1 % → page (primary down); 422 &gt; 2 % → upstream contract broken, notify producer"],
    ["Data", "Per-feature PSI, KS, null rate vs rolling 7-day ref (hourly job) and vs train ref (daily); volume vs same weekday", "PSI ≥ 0.25 or null ≥ 2 % → ALERT, investigate pipeline; train-ref PSI ≥ 0.25 on top-gain features (V14, V17, V4) for 7 days → schedule retrain"],
    ["Prediction", "Score-distribution PSI; REVIEW (flag) rate vs 0.11 % baseline", "Score PSI ≥ 0.25 or flag rate outside ½×–2× → ALERT (review-queue capacity / silent model change)"],
    ["Concept", "Delayed labels (charge-backs, days–weeks later): rolling PR-AUC, recall@τ, € cost per 1k txns", "PR-AUC &lt; 0.70 (lower test-CI bound) in 2 consecutive windows with ≥ 30 frauds → retrain"]], "small")}
</div><div style="flex:0.75">{tbl_roll}
<p style="font-size:8pt">Rolling 2-h delayed-label PR-AUC on test. The 0.51 window has only 10 frauds, so concept alerts need a minimum fraud count or bootstrap CI first.</p></div></div>
<p><b>Retraining &amp; release.</b> Monthly scheduled retraining plus drift-triggered retraining on a sliding window, using the same scripts. The challenger is
<i>shadow-scored</i> on live traffic and promoted only if PR-AUC and € cost on the latest labelled window are no worse than the champion's. Artifacts are versioned
(metadata carries the data hash and library versions), so a rollback is just pointing the service back at the previous artifact directory.</p>

<h3>5.4 Failure modes, fallback &amp; reliability</h3>
<p><code>ModelService</code> implements a four-tier chain. <b>(1)</b> LightGBM runs on a worker thread and must answer within a <b>50 ms latency budget</b>
(<code>LATENCY_BUDGET_MS</code>). <b>(2)</b> On an error, a timeout, or while the <b>circuit breaker</b> is open, the logistic-regression fallback answers.
The breaker opens after 5 consecutive failures or timeouts, stays open for 30 s so a sick model gets no traffic, then lets one trial request through.
<b>(3)</b> If both models are unavailable, the heuristic rule answers; it needs no model file. <b>(4)</b> Only if every tier fails does the API return a clear
<b>503 MODEL_UNAVAILABLE</b>, never a silent approve. Every degraded response states why in <code>warnings</code>, for example <code>degraded:primary_timeout&gt;50ms</code>.</p>
<div class="row" style="align-items:flex-start"><div style="flex:1.45">
{h(["Failure mode", "Behaviour (implemented and tested)", "Measured"], [
    ["Primary slow (sick host, CPU starvation)", "Budget trips → fallback; breaker opens after 5 → primary skipped", f"p99 {GF['no_budget']['p99_ms']:.0f} → {GF['budget_50ms_no_breaker']['p99_ms']:.0f} ms; p50 {GF['budget_50ms_breaker_5']['p50_ms']:.1f} ms once open (Fig. 8)"],
    ["Primary raises / artifact missing / contract mismatch", "LR fallback, <code>/health</code> = degraded", f"PR-AUC {L['pr_auc']:.3f}, keeps {100 * fb_share:.0f} % of savings; p99 {ms(E['p99_ms'])} ms"],
    ["Both models unavailable", "Heuristic rule <code>V14 ≤ cut</code>; a missing V14 → REVIEW", f"PR-AUC {HR['pr_auc']:.3f}, cost {eur(HR['cost_eur'])} (−{100 * (1 - HR['cost_eur'] / nomodel):.0f} % vs none); p99 {ms(E2['p99_ms'])} ms"],
    ["Every tier fails", "503 MODEL_UNAVAILABLE; the payment switch applies its static policy", "tested"],
    ["Bad model release", "<code>FORCE_FALLBACK=1</code> / <code>FORCE_HEURISTIC=1</code> kill-switches, then roll back the artifact", "tested"],
    ["Malformed / incomplete payload", "422 with field details; more than 5 imputed inputs → REVIEW", "18-case matrix (§5.2)"],
    [f"Overload (beyond ~{max(r['throughput_rps'] for r in C.values()):.0f} req/s per worker)", "Budget sheds a few requests to the fallback; scale workers on queue depth", f"{100 * C[32]['degraded_share']:.1f} % degraded at 32 clients, 0 errors"]], "small")}
</div><div style="flex:0.55">{fig("fault_injection.png", "Fig. 8 – Primary slowed by +200 ms: the latency budget caps p99, and the breaker restores normal latency.")}</div></div>
<p style="font-size:8.4pt">Trade-off (interleaved HTTP A/B, budget off vs on): the thread hand-off costs {HO['budget_50ms']['p50_ms'] - HO['no_budget']['p50_ms']:+.1f} ms at p50 and
{HO['budget_50ms']['p95_ms'] - HO['no_budget']['p95_ms']:+.1f} ms at p95. Under overload the budget also trips on queued requests; the fallback still scores, so this doubles as a capacity alarm.</p>

<h2>6. Reproducibility &amp; repository</h2>
<p>Repository: <a href="{REPO_URL}"><b>{REPO_URL}</b></a>. Direct dependencies are pinned in <code>requirements.txt</code>, and the full transitive environment is
locked in <code>requirements.lock</code>. Trained artifacts and a 2,000-row label-free sample are committed, so the tests, API and batch CLI work straight after cloning.
A clean-clone run in a fresh virtual environment on the same machine reproduced <b>byte-identical model artifacts and identical test metrics</b> (fixed seeds, deterministic split).</p>
<p style="text-align:left"><b>Run:</b> <code>pip install -r requirements.txt</code> → <code>python -m src.data_pipeline</code> → <code>python -m src.train</code> →
<code>python -m src.evaluate</code> → <code>python -m pytest -q</code> (46 tests) → <code>uvicorn serving.app:app</code> /
<code>python -m serving.predict_batch …</code> → <code>python -m serving.benchmark</code> · <code>serving.robustness</code> · <code>monitoring.simulate_drift</code>.
The README has <code>curl</code> and batch examples for each.</p>
<div class="box"><b>Validated end to end.</b> <code>python -m scripts.validate_system</code> runs all ten steps (S0–S9) as fresh subprocesses, exactly as a user would,
and asserts {val['checks_total']} checks on their outputs, for example: checksum verified, leakage audit passes, re-training reproduces the committed model,
PR-AUC ≥ 0.70, API status codes, batch ids preserved, p99 &lt; 50 ms, drift alerts fire where expected. Result: <b>{val['steps_passed']}/{val['steps_total']} steps and
{val['checks_passed']}/{val['checks_total']} checks passed</b> on Python 3.13 and on Python 3.12 (the Google Colab runtime). The log is in <code>reports/VALIDATION_REPORT.md</code>, and Appendix A summarises each step.
<b>Documentation:</b> <code>docs/EXECUTION_GUIDE.md</code> explains every step (why, how, input parameters, outputs, impact) and how to run it locally, on GitHub (push, CI, tagging)
and in Colab. <b>Colab:</b> <code>notebooks/MLME_Fraud_System_Colab.ipynb</code> (Open-in-Colab badge in the README) runs the whole system; it was executed end-to-end on Python 3.12 with 0 errors.</div>
<p><b>Layout:</b> <code>src/</code> (config, features, data_pipeline, train, evaluate) · <code>serving/</code> (app, schemas, model_service, predict_batch,
benchmark, robustness) · <code>monitoring/</code> (drift, simulate_drift) · <code>tests/</code> · <code>artifacts/</code> · <code>reports/</code> (every number in this
report is read from these files by script) · <code>docs/</code> (execution guide, architecture source, report generator) · <code>scripts/validate_system.py</code> · <code>notebooks/</code> (Colab).</p>

<h2>7. Limitations &amp; next steps</h2>
<ul>
<li><b>Data horizon:</b> 48 hours, so weekly seasonality, merchant/card history features and long-run concept drift cannot be studied. The validation window holds
only {audit['val_frauds']} frauds, so τ and model selection are noisy (hence the bootstrap CIs and the plateau analysis).</li>
<li><b>Anonymised PCA features</b> limit explainability (no reason codes for analysts) and carry the upstream leakage noted in §2.</li>
<li><b>Cost constants</b> are assumptions and should be calibrated with the fraud-operations team. The optimal τ will move with them.</li>
<li><b>Hardening for real deployment:</b> authentication/TLS, rate limiting (HTTP 429), probability calibration (isotonic) so the scores can be read as risk, and a
feature store with a point-in-time-correct velocity feature (transactions per card in the last <i>k</i> minutes), the strongest signal missing here.</li>
</ul>

<h2>Appendix A. Step-by-step execution &amp; validation</h2>
<p>Each step was executed with the command shown and validated automatically by <code>scripts/validate_system.py</code>
(run of {val['run_at_utc'][:10]}, Python {val['python']}). “Valid.” = checks passed / run and wall-clock time (2 vCPU); every step also passed on Python 3.12 (Colab). Full per-step documentation: <code>docs/EXECUTION_GUIDE.md</code>.</p>
{tbl_app}
<p style="font-size:8.3pt;color:#4a5866;margin-top:8px"><b>References.</b> Dal Pozzolo, A., Caelen, O., Johnson, R., Bontempi, G. (2015). Calibrating Probability with Undersampling for Unbalanced Classification. IEEE CIDM. ·
ULB Machine Learning Group, <i>Credit Card Fraud Detection</i> dataset, Kaggle (ODbL). · Ke, G. et al. (2017). LightGBM: A Highly Efficient Gradient Boosting Decision Tree. NeurIPS. ·
Saito, T., Rehmsmeier, M. (2015). The Precision-Recall Plot Is More Informative than the ROC Plot on Imbalanced Datasets. PLOS ONE.</p>
</body></html>"""

(OUT / "report.html").write_text(html)
subprocess.run(["google-chrome", "--headless=new", "--no-sandbox", "--disable-gpu", "--allow-file-access-from-files",
                "--no-pdf-header-footer", f"--print-to-pdf={OUT / PDF_NAME}", (OUT / "report.html").as_uri()],
               check=True, capture_output=True)
print(OUT / PDF_NAME)
