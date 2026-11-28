"""Generate docs/EXECUTION_GUIDE.md and notebooks/MLME_Fraud_System_Colab.ipynb from step_docs.STEPS."""
import json
import sys
from pathlib import Path

import nbformat as nbf

sys.path.insert(0, str(Path(__file__).parent))
from step_docs import STEPS  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
GH_USER, REPO_NAME = "tarunmalik84-beep", "mini-production-ml-system"
REPO_URL = f"https://github.com/{GH_USER}/{REPO_NAME}"
NB_PATH = "notebooks/MLME_Fraud_System_Colab.ipynb"
COLAB_URL = f"https://colab.research.google.com/github/{GH_USER}/{REPO_NAME}/blob/main/{NB_PATH}"
BADGE = f"[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]({COLAB_URL})"
val = json.loads((REPO / "reports/validation_report.json").read_text())
vstep = {s["id"]: s for s in val["steps"]}


def step_md(s: dict, level="###", with_validation=True) -> str:
    L = [f"{level} {s['id']} · {s['title']}", "",
         f"**Why this step.** {s['why']}", "",
         f"**How it runs.** {s['how']}", "", "```bash", *s["commands"], "```", "",
         "| Input / parameter | Description |", "|---|---|",
         *[f"| `{k}` | {v} |" if not k[0].isupper() or "/" in k or "." in k else f"| {k} | {v} |" for k, v in s["inputs"]], "",
         "| Output | Description |", "|---|---|",
         *[f"| `{k}` | {v} |" if ("/" in k or "." in k) else f"| {k} | {v} |" for k, v in s["outputs"]], ""]
    if with_validation and s["id"] in vstep:
        v = vstep[s["id"]]
        L += [f"**Validation ({sum(c['passed'] for c in v['checks'])}/{len(v['checks'])} checks passed, {v['seconds']} s).** " +
              "; ".join(f"{'✅' if c['passed'] else '❌'} {c['check']}" for c in v["checks"]), ""]
    elif s["id"] == "S10":
        L += [f"**Validation.** {val['steps_passed']}/{val['steps_total']} steps, {val['checks_passed']}/{val['checks_total']} checks passed "
              f"(Python {val['python']}).", ""]
    L += [f"**Impact on the ML system.** {s['impact']}", ""]
    return "\n".join(L)


# =========================================================================== GUIDE
_rows = ["| Step | What it does | Command | Main output | Validated |", "|---|---|---|---|---|"]
for s in STEPS:
    if s["id"] in vstep:
        ch = vstep[s["id"]]["checks"]
        ok = f"{sum(c['passed'] for c in ch)}/{len(ch)} ✅"
    else:
        ok = f"{val['checks_passed']}/{val['checks_total']} ✅"
    cmd = s.get("key", s["commands"][0].split("  ")[0].strip())
    _rows.append(f"| {s['id']} | {s['title']} | `{cmd}` | {s['outputs'][0][0]} | {ok} |")
overview = "\n".join(_rows)

guide = f"""# Execution & Validation Guide — Mini Production ML System (Fraud Scoring)

**Student:** Tarun Malik · **ID:** 2025em1200357 · **Repository:** <{REPO_URL}> · {BADGE}

This guide explains every step of the system: **why** it exists, **how** it runs, its **input parameters**, its **outputs** and its **impact on the
ML system**. It also covers the three ways to execute it: **(A) locally from the code, (B) on GitHub, (C) in Google Colab**.
Every step was executed and validated with `python -m scripts.validate_system`. Latest run: **{val['steps_passed']}/{val['steps_total']} steps, {val['checks_passed']}/{val['checks_total']} checks
passed**, on Python 3.13 and on Python 3.12 (the Colab runtime). Full log: [`reports/VALIDATION_REPORT.md`](../reports/VALIDATION_REPORT.md).

## Contents
1. Step overview
2. Part A — Running the code locally (step by step)
3. Part B — GitHub: publishing, CI and submission
4. Part C — Google Colab: running the notebook
5. Part D — Troubleshooting

## 1. Step overview

{overview}

Data flow: `creditcard.csv` → **S1** split → **S2** artifacts → (**S3** evaluation · **S5** API · **S6** batch) → **S7–S9** operational checks → **S10** validation report.

## 2. Part A — Running the code locally

**Prerequisites.** Python ≥ 3.11, git and about 500 MB of disk space (the dataset is 102 MB). No GPU needed. Tested on Linux with 2 vCPU. macOS and Windows use the same
commands; on Windows, activate the venv with `.venv\\Scripts\\activate` and use the `python -m …` commands instead of `make`.

```bash
git clone {REPO_URL}.git
cd {REPO_NAME}
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The trained artifacts are committed, so **S4–S8 work immediately after cloning**. S1–S3 and S9 need the dataset, which S1 downloads automatically.
Run the steps in order:

{chr(10).join(step_md(s) for s in STEPS)}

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
name `{REPO_NAME}`, owner `{GH_USER}`, visibility **Public**. Do **not** add a README, .gitignore or licence (the repo already has them).
**Output:** an empty repo at <{REPO_URL}>.

### B2 · Push the code
```bash
cd {REPO_NAME}                      # the unzipped folder (already a git repo with history)
git remote add origin {REPO_URL}.git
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
1. Open <{REPO_URL}> in a private/incognito window. It must load without login, which proves the repo is public.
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
Click the badge {BADGE} in the README (it works once the repo is public), or in Colab go to **File → Open notebook → GitHub** and enter
`{GH_USER}/{REPO_NAME}`, then pick `{NB_PATH}`. The default **CPU** runtime is enough; no GPU is needed.

### C2 · Run
**Runtime → Run all.** The notebook repeats S0–S10 with the same documentation as above, then shows the tables and figures inline. Expected time
on a standard runtime is about 6–10 minutes (the dataset download is ~15 s; training ~1 min).

| Notebook section | What happens in Colab | Notes |
|---|---|---|
| Setup | `git clone` the repo into `/content/{REPO_NAME}`, `pip install -r requirements.txt` | pip may print *dependency-conflict* warnings about Colab's pre-installed packages. They are harmless: every step runs as a fresh `python -m …` subprocess using the pinned versions |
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
"""
(REPO / "docs/EXECUTION_GUIDE.md").write_text(guide)

# =========================================================================== NOTEBOOK
nb = nbf.v4.new_notebook()
nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
               "language_info": {"name": "python"}, "colab": {"provenance": [], "toc_visible": True}}
C = []
md = lambda t: C.append(nbf.v4.new_markdown_cell(t))
code = lambda t: C.append(nbf.v4.new_code_cell(t))

md(f"""# Mini Production ML System — Real-Time Card Fraud Scoring
**BITS Pilani WILP · ML Model Engineering · Tarun Malik (2025em1200357)** · Repository: <{REPO_URL}>

{BADGE}

This notebook runs the **whole production ML system end to end** in Google Colab and validates every step:
data → leak-free split → training → evaluation → tests → REST API → batch scoring → benchmark → robustness → drift monitoring → full validation.
For each step it explains **why** the step exists, **how** it runs, its **inputs/parameters**, its **outputs** and its **impact** on the ML system.

> The notebook is a *runner*, not the implementation. All logic lives in the repository's Python modules (`src/`, `serving/`, `monitoring/`),
> and each step runs as a fresh `python -m …` subprocess, exactly as it would on a server. Use **Runtime → Run all** (CPU runtime; ~6–10 min).""")
md("## Setup: clone the repository and install pinned dependencies")
code(f"""import os, sys, subprocess, json, csv, html, time, urllib.request
IN_COLAB = "google.colab" in sys.modules
REPO_URL = "{REPO_URL}.git"
REPO_DIR = os.environ.get("MLME_REPO_DIR", "/content/{REPO_NAME}" if IN_COLAB else os.path.abspath("{REPO_NAME}"))
if not os.path.isdir(REPO_DIR):
    subprocess.run(["git", "clone", "-q", REPO_URL, REPO_DIR], check=True)
os.chdir(REPO_DIR)
for k in ("LATENCY_BUDGET_MS", "FORCE_FALLBACK", "FORCE_HEURISTIC", "BREAKER_FAILURES", "BREAKER_COOLDOWN_S"):
    os.environ.pop(k, None)   # start from the standard serving config (no leftover overrides)
print("Python", sys.version.split()[0], "| Colab:", IN_COLAB, "| repo:", os.getcwd())
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"], check=True)
print("pinned requirements installed")""")
code('''from IPython.display import display, HTML, Image, Markdown

def sh(cmd, tail=25):
    """Run a repo command as a fresh subprocess (like a server would) and show the last lines."""
    t0 = time.time()
    p = subprocess.run([sys.executable, "-m", *cmd.split()], capture_output=True, text=True)
    lines = (p.stdout + p.stderr).strip().splitlines()
    print("\\n".join(l for l in lines[-tail:] if "Warning" not in l))
    print(f"\\n[exit code {p.returncode} · {time.time() - t0:.1f}s]")
    return p.returncode

def show_csv(path, n=15, cols=None):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    cols = cols or list(rows[0])
    head = "".join(f"<th>{html.escape(c)}</th>" for c in cols)
    def fmt(v):
        try:
            x = float(v); return f"{x:,.4f}" if abs(x) < 1000 and x != int(x) else f"{x:,.0f}"
        except ValueError:
            return html.escape(v[:70])
    body = "".join("<tr>" + "".join(f"<td>{fmt(r.get(c, ''))}</td>" for c in cols) + "</tr>" for r in rows[:n])
    display(HTML(f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"))

def show_json(path, keys=None):
    d = json.load(open(path))
    print(json.dumps({k: d[k] for k in keys} if keys else d, indent=2)[:3000])

def show_doc(text):
    display(Markdown(text))''')

for s in STEPS:
    md(step_md(s, level="##", with_validation=False))
    i = s["id"]
    if i == "S0":
        code('rc = sh("scripts.validate_system --only S0")\nassert rc == 0, "environment does not match requirements.txt"')
    elif i == "S1":
        code('rc = sh("src.data_pipeline", tail=8)\nassert rc == 0\nshow_json("reports/split_audit.json")')
    elif i == "S2":
        code('rc = sh("src.train", tail=12)\nassert rc == 0\nshow_csv("reports/model_selection.csv")\n'
             'show_json("artifacts/model_metadata.json", ["model_version", "selected_candidate", "decision_threshold", "fallback_threshold", "cost_model", "hyperparameters", "validation"])')
    elif i == "S3":
        code('rc = sh("src.evaluate", tail=10)\nassert rc == 0\nshow_csv("reports/test_metrics_table.csv")\n'
             'm = json.load(open("reports/test_metrics.json"))\nd = m["models"]["LightGBM sqrt-weighted (deployed)"]\n'
             'print(f"PR-AUC {d[\'pr_auc\']:.3f} (95% CI {d[\'pr_auc_ci95\'][0]:.3f}-{d[\'pr_auc_ci95\'][1]:.3f}) | cost €{d[\'cost_eur\']:,.0f} vs no-model €{m[\'no_model_cost_eur\']:,.0f}")\n'
             'for f in ["pr_curve_test", "cost_curve_val", "confusion_matrix_test", "feature_importance"]:\n    display(Image(f"reports/figures/{f}.png", width=480))')
        code('# Anomaly-detection view: Isolation Forest trained WITHOUT labels vs the supervised model\n'
             'rc = sh("src.anomaly", tail=0)\nassert rc == 0\n'
             'a = json.load(open("reports/anomaly_results.json"))\n'
             'print(f"Isolation Forest PR-AUC {a[\'iforest\'][\'test_pr_auc\']:.3f} | LightGBM {a[\'lightgbm\'][\'test_pr_auc\']:.3f} | "\n'
             '      f"blend weight chosen on val = {a[\'blend\'][\'weight_on_lightgbm_chosen_on_val\']} -> PR-AUC {a[\'blend\'][\'test_pr_auc\']:.3f}")\n'
             'print(f"Top-1% anomalies contain {a[\'iforest\'][\'test_recall_in_top1pct\']:.0%} of frauds; "\n'
             '      f"{a[\'complementarity\'][\'of_which_in_iforest_top1pct\']} of the {a[\'complementarity\'][\'frauds_missed_by_lightgbm\']} frauds LightGBM missed")\n'
             'display(Image("reports/figures/anomaly_pr.png", width=480))')
    elif i == "S4":
        code('rc = sh("pytest -q -p no:cacheprovider", tail=6)\nassert rc == 0, "tests failed"')
    elif i == "S5":
        code('''import socket
api = subprocess.Popen([sys.executable, "-m", "uvicorn", "serving.app:app", "--port", "8000", "--log-level", "warning"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
BASE = "http://127.0.0.1:8000"
for _ in range(100):
    try:
        urllib.request.urlopen(BASE + "/health", timeout=1); break
    except Exception:
        time.sleep(0.2)

def call(method, path, body=None, raw=None):
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    req = urllib.request.Request(BASE + path, data=data, method=method, headers={"content-type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read()), dict(r.headers)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read()), dict(e.headers)

row = next(csv.DictReader(open("data/sample_unseen.csv")))
txn = {k: (v if k == "transaction_id" else float(v)) for k, v in row.items()}
for title, args in [("GET /health", ("GET", "/health")),
                    ("POST /predict (valid)", ("POST", "/predict", txn)),
                    ("POST /predict (missing Amount)", ("POST", "/predict", {k: v for k, v in txn.items() if k != "Amount"})),
                    ("POST /predict (malformed JSON)", ("POST", "/predict", None, b"{not json")),
                    ("POST /predict/batch (3 records)", ("POST", "/predict/batch", {"transactions": [txn] * 3})),
                    ("GET /metrics", ("GET", "/metrics"))]:
    status, body, headers = call(*args)
    print(f"{title} -> HTTP {status}  (X-Request-ID {headers.get('x-request-id')}, {headers.get('x-process-time-ms')} ms)")
    print("   ", json.dumps(body)[:300])''')
        code('api.terminate(); api.wait(); print("API stopped")')
    elif i == "S6":
        code('rc = sh("serving.predict_batch --input data/sample_unseen.csv --output reports/scored_sample.csv --id-col transaction_id", tail=4)\n'
             'assert rc == 0\nshow_csv("reports/scored_sample.csv", n=8)')
    elif i == "S7":
        code('rc = sh("serving.benchmark -n 400", tail=14)\nassert rc == 0\n'
             'b = json.load(open("reports/benchmark.json"))\nfor k in ["A_in_process_single", "B_http_sequential", "E_http_fallback_sequential"]:\n'
             '    v = b[k]; print(f"{k:28s} p50 {v[\'p50_ms\']:.1f}  p95 {v[\'p95_ms\']:.1f}  p99 {v[\'p99_ms\']:.1f} ms")\n'
             'for r in b["C_http_concurrency"]:\n    print(f"concurrency {r[\'concurrency\']:>2}: p99 {r[\'p99_ms\']:.1f} ms, {r[\'throughput_rps\']:.0f} req/s, errors {r[\'error_rate\']:.0%}")\n'
             'print(f"batch CLI: {b[\'F_batch_throughput\'][-1][\'records_per_sec\']:,.0f} records/s")\n'
             'v = b["E2_http_heuristic_sequential"]; print(f"heuristic-only mode: p50 {v[\'p50_ms\']:.1f} p99 {v[\'p99_ms\']:.1f} ms")\n'
             'for k, v in b["G_fault_injection"].items():\n'
             '    print(f"fault injection (+200 ms), {k:24s}: p50 {v[\'p50_ms\']:6.1f}  p99 {v[\'p99_ms\']:6.1f} ms  primary share {v[\'share_primary\']:.0%}")\n'
             'display(Image("reports/figures/latency_concurrency.png", width=480))\n'
             'display(Image("reports/figures/fault_injection.png", width=420))')
    elif i == "S8":
        code('rc = sh("serving.robustness", tail=0)\nassert rc == 0\nshow_csv("reports/robustness.csv", n=20, cols=["case", "status", "outcome", "warnings"])')
    elif i == "S9":
        code('rc = sh("monitoring.simulate_drift", tail=0)\nassert rc == 0\n'
             'show_csv("reports/drift_scenarios.csv", cols=["scenario", "train_ref_alerts", "rolling_ref_alerts", "rolling_ref_warns", "rolling_flagged", "score_psi_train_ref", "pr_auc"])\n'
             'show_csv("reports/rolling_performance.csv")\ndisplay(Image("reports/figures/drift_psi.png", width=900))')
        code('''# Drift CLI as an ops job would use it: build a rolling reference, then check a normal and a shifted window
rows = list(csv.DictReader(open("data/sample_unseen.csv")))
def write(path, part, shift=0.0):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader()
        w.writerows([{**r, "V14": float(r["V14"]) + shift} for r in part])
write("/tmp/ref_window.csv", rows[::2]); write("/tmp/today.csv", rows[1::2]); write("/tmp/today_shifted.csv", rows[1::2], 3.0)
sh("monitoring.drift --build-reference /tmp/ref_window.csv --output /tmp/ref.json", tail=1)
print("normal window  -> exit", sh("monitoring.drift --input /tmp/today.csv --reference /tmp/ref.json", tail=2), "(0 = OK)")
print("shifted window -> exit", sh("monitoring.drift --input /tmp/today_shifted.csv --reference /tmp/ref.json", tail=4), "(2 = ALERT -> page on-call)")''')
    elif i == "S10":
        code('rc = sh("scripts.validate_system --quick", tail=16)\n'
             'report = open("reports/VALIDATION_REPORT.md").read()\ndisplay(Markdown(report.split("## S0")[0]))\nassert rc == 0, "some checks failed - see reports/VALIDATION_REPORT.md"')

md("## Download the evidence\nZips `reports/` (metrics, figures, benchmark, drift, validation log) and `artifacts/` (model + metadata) and downloads them in Colab.")
code('''import shutil
shutil.make_archive("/tmp/mlme_run_outputs", "zip", root_dir=".", base_dir="reports")
shutil.make_archive("/tmp/mlme_artifacts", "zip", root_dir=".", base_dir="artifacts")
print("created /tmp/mlme_run_outputs.zip and /tmp/mlme_artifacts.zip")
if IN_COLAB:
    from google.colab import files
    files.download("/tmp/mlme_run_outputs.zip"); files.download("/tmp/mlme_artifacts.zip")''')
nb.cells = C
(REPO / "notebooks").mkdir(exist_ok=True)
nbf.write(nb, REPO / NB_PATH)
print("written guide + notebook")
