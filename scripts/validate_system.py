"""End-to-end validation harness: runs every pipeline step exactly as a user
would (as a fresh subprocess), then asserts on the artefacts each step produced.

Usage:
    python -m scripts.validate_system            # full run (~6-8 min on 2 vCPU)
    python -m scripts.validate_system --quick    # shorter benchmark (~3 min)

Outputs:
    reports/validation_report.json   machine-readable results per step / check
    reports/VALIDATION_REPORT.md     human-readable log (linked from the README)
Exit code 0 only if every check passes.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import re
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from importlib import metadata as md
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
ART = ROOT / "artifacts"
PY = sys.executable


# --------------------------------------------------------------------------- helpers
# Ops overrides that change serving behaviour. Validation must test the *standard*
# configuration, so they are stripped from every child process (a leftover
# `os.environ["LATENCY_BUDGET_MS"] = ...` in a notebook must not leak in).
OVERRIDES = ("LATENCY_BUDGET_MS", "FORCE_FALLBACK", "FORCE_HEURISTIC", "BREAKER_FAILURES", "BREAKER_COOLDOWN_S")


def clean_env(**extra: str) -> dict:
    env = {k: v for k, v in os.environ.items() if k not in OVERRIDES}
    env.update(extra)
    return env


def tidy(text: str) -> str:
    """Make logs portable: absolute repo paths -> '.'."""
    return text.replace(str(ROOT) + os.sep, "./").replace(str(ROOT), ".")


def run(cmd: list[str], timeout: int = 1800) -> tuple[int, str, float]:
    t0 = time.perf_counter()
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout, env=clean_env())
    return p.returncode, tidy(p.stdout + p.stderr), time.perf_counter() - t0


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_head_sha256(rel: str) -> str | None:
    try:
        blob = subprocess.run(["git", "show", f"HEAD:{rel}"], cwd=ROOT, capture_output=True, timeout=30)
        return hashlib.sha256(blob.stdout).hexdigest() if blob.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def check(name: str, ok: bool, detail="") -> dict:
    return {"check": name, "passed": bool(ok), "detail": str(detail)}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# --------------------------------------------------------------------------- steps
def s0_environment(_):
    checks = [check("Python >= 3.11", sys.version_info >= (3, 11), platform.python_version())]
    for line in (ROOT / "requirements.txt").read_text().splitlines():
        line = line.split("#")[0].strip()
        if "==" not in line:
            continue
        pkg, ver = line.split("==")
        try:
            got = md.version(pkg)
        except md.PackageNotFoundError:
            got = "not installed"
        checks.append(check(f"{pkg}=={ver}", got == ver, got))
    return 0, "", 0.0, checks


def s1_data(_):
    rc, out, dt = run([PY, "-m", "src.data_pipeline"])
    a = json.loads((REPORTS / "split_audit.json").read_text())
    sample = read_csv(ROOT / "data" / "sample_unseen.csv")
    total = a["train_rows"] + a["val_rows"] + a["test_rows"]
    return rc, out, dt, [
        check("exit code 0", rc == 0, rc),
        check("dataset SHA-256 verified", "checksum OK" in out),
        check("exact duplicates removed (284,807 -> 283,726)", total == 283_726, f"{total:,} rows after cleaning"),
        check("strict time ordering train < val < test", a["time_ordering_ok"], a["cutoffs_seconds"]),
        check("no row overlap between partitions", a["index_overlap"] == 0, a["index_overlap"]),
        check("target not among model inputs", a["target_not_in_inputs"]),
        check("raw Time not used as a feature", a["raw_time_used_as_feature"] is False),
        check("every partition contains frauds", min(a["train_frauds"], a["val_frauds"], a["test_frauds"]) > 0,
              f"{a['train_frauds']}/{a['val_frauds']}/{a['test_frauds']}"),
        check("unseen sample: 2,000 rows, has ids, no label",
              len(sample) == 2000 and "transaction_id" in sample[0] and "Class" not in sample[0], len(sample)),
    ]


def committed_artifact(rel: str):
    """Load the committed (HEAD) version of an artifact straight from git, or None."""
    import io
    import joblib
    try:
        blob = subprocess.run(["git", "show", f"HEAD:{rel}"], cwd=ROOT, capture_output=True, timeout=30)
        return joblib.load(io.BytesIO(blob.stdout)) if blob.returncode == 0 else None
    except Exception:
        return None


def s2_train(_):
    import joblib
    import pandas as pd
    sys.path.insert(0, str(ROOT))
    from src.config import RAW_INPUT_FEATURES
    before = {p.name: git_head_sha256(f"artifacts/{p.name}") for p in ART.glob("*.joblib")}
    committed = {name: committed_artifact(f"artifacts/{name}") for name in before}
    rc, out, dt = run([PY, "-m", "src.train"])
    meta = json.loads((ART / "model_metadata.json").read_text())
    sel = {r["model"]: float(r["val_pr_auc"]) for r in read_csv(REPORTS / "model_selection.csv")}
    files = ["fraud_pipeline.joblib", "fallback_logreg.joblib", "model_metadata.json", "drift_reference.json"]
    best = meta["selected_candidate"]
    checks = [
        check("exit code 0", rc == 0, rc),
        check("4 artifacts written", all((ART / f).exists() for f in files), files),
        check("8 candidates evaluated on VALIDATION", len(sel) == 8, sorted(sel)),
        check("selected model is a LightGBM candidate", best.startswith("lgbm"), best),
        check("selected model beats logistic baseline on val PR-AUC", sel[best] >= sel["logreg_balanced"],
              f"{sel[best]:.4f} vs {sel['logreg_balanced']:.4f}"),
        check("dummy baseline PR-AUC ~ prevalence (< 0.01)", sel["dummy_prior"] < 0.01, f"{sel['dummy_prior']:.4f}"),
        check("decision threshold in (0,1)", 0 < meta["decision_threshold"] < 1, meta["decision_threshold"]),
        check("model_version is content-addressed (stable across identical re-trains)",
              meta["model_version"].endswith(sha256(ART / "fraud_pipeline.joblib")[:10]), meta["model_version"]),
        check("metadata records data hash, cut-offs, env versions",
              all(k in meta for k in ("data", "env", "hyperparameters", "model_version")), meta["model_version"]),
    ]
    # Reproducibility. Bit-identical files are only guaranteed on the same CPU/BLAS;
    # across hardware (e.g. Colab vs a laptop) the meaningful criterion is that the
    # re-trained model makes the same predictions as the committed one.
    X = pd.read_csv(ROOT / "data" / "sample_unseen.csv")[RAW_INPUT_FEATURES]
    thr = {"fraud_pipeline.joblib": meta["decision_threshold"], "fallback_logreg.joblib": meta["fallback_threshold"]}
    for name, old_model in committed.items():
        if old_model is None:
            continue
        p_new = joblib.load(ART / name).predict_proba(X)[:, 1]
        p_old = old_model.predict_proba(X)[:, 1]
        mean_diff, max_diff = float(abs(p_new - p_old).mean()), float(abs(p_new - p_old).max())
        same_dec = float(((p_new >= thr[name]) == (p_old >= thr[name])).mean())
        identical = sha256(ART / name) == before[name]
        checks.append(check(f"re-trained {name} reproduces committed predictions (2,000 unseen rows)",
                            mean_diff < 1e-3 and same_dec >= 0.999,
                            f"byte-identical={identical}, mean |Δp|={mean_diff:.1e}, max |Δp|={max_diff:.1e}, "
                            f"same decisions={same_dec:.2%}"))
    return rc, out, dt, checks


def s3_evaluate(_):
    rc, out, dt = run([PY, "-m", "src.evaluate"])
    rc2, out2, dt2 = run([PY, "-m", "src.anomaly"])
    an = json.loads((REPORTS / "anomaly_results.json").read_text())
    out, dt = out + out2, dt + dt2
    m = json.loads((REPORTS / "test_metrics.json").read_text())
    d, lr = m["models"]["LightGBM sqrt-weighted (deployed)"], m["models"]["LogReg balanced (baseline)"]
    prior = m["test_frauds"] / m["test_rows"]
    figs = ["pr_curve_test.png", "cost_curve_val.png", "confusion_matrix_test.png", "feature_importance.png"]
    return rc, out, dt, [
        check("exit code 0", rc == 0, rc),
        check("test PR-AUC >= 0.70", d["pr_auc"] >= 0.70, f"{d['pr_auc']:.4f}"),
        check("PR-AUC 95% CI lower bound >> prevalence", d["pr_auc_ci95"][0] > 50 * prior,
              f"CI {d['pr_auc_ci95'][0]:.3f}-{d['pr_auc_ci95'][1]:.3f}, prior {prior:.4f}"),
        check("model cost < baseline cost < no-model cost",
              d["cost_eur"] < lr["cost_eur"] < m["no_model_cost_eur"],
              f"€{d['cost_eur']:,.0f} < €{lr['cost_eur']:,.0f} < €{m['no_model_cost_eur']:,.0f}"),
        check("precision at operating point >= 0.80", d["precision"] >= 0.80, f"{d['precision']:.3f}"),
        check("duplicate rows do not inflate the score",
              abs(m["duplicate_sensitivity"]["pr_auc_novel_only"] - d["pr_auc"]) < 0.01,
              m["duplicate_sensitivity"]),
        check("4 evaluation figures written", all((REPORTS / "figures" / f).exists() for f in figs), figs),
        check("heuristic rule baseline beats no-model cost",
              m["models"]["Heuristic rule (V14 cut)"]["cost_eur"] < m["no_model_cost_eur"],
              f"€{m['models']['Heuristic rule (V14 cut)']['cost_eur']:,.0f}"),
        check("anomaly comparison ran (Isolation Forest, labels unused)", rc2 == 0 and an["iforest"]["test_pr_auc"] > prior,
              f"IForest PR-AUC {an['iforest']['test_pr_auc']:.3f} vs LightGBM {an['lightgbm']['test_pr_auc']:.3f}"),
    ]


def s4_tests(_):
    rc, out, dt = run([PY, "-m", "pytest", "-q", "-p", "no:cacheprovider"])
    mres = re.search(r"(\d+) passed", out)
    failed = re.search(r"(\d+) failed", out)
    return rc, out, dt, [
        check("pytest exit code 0", rc == 0, rc),
        check("all tests passed", mres is not None and failed is None, mres.group(0) if mres else out[-200:]),
    ]


def s5_api(_):
    import httpx
    port = free_port()
    t0 = time.perf_counter()
    proc = subprocess.Popen([PY, "-m", "uvicorn", "serving.app:app", "--port", str(port), "--log-level", "warning"],
                            cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, text=True,
                            env=clean_env(LATENCY_BUDGET_MS="50"))
    url = f"http://127.0.0.1:{port}"
    checks, log = [], []
    try:
        for _ in range(100):
            try:
                httpx.get(url + "/health", timeout=1); break
            except httpx.HTTPError:
                time.sleep(0.2)
        row = read_csv(ROOT / "data" / "sample_unseen.csv")[0]
        payload = {k: (v if k == "transaction_id" else float(v)) for k, v in row.items()}
        with httpx.Client(base_url=url, timeout=10) as c:
            h = c.get("/health"); log.append(f"GET /health -> {h.status_code} {h.text}")
            checks.append(check("GET /health -> 200 ok, breaker closed, 50 ms budget",
                                h.status_code == 200 and h.json()["status"] == "ok"
                                and h.json()["circuit_breaker"] == "closed" and h.json()["latency_budget_ms"] == 50, h.json()))
            r = c.post("/predict", json=payload); b = r.json(); log.append(f"POST /predict -> {r.status_code} {r.text}")
            checks.append(check("POST /predict valid -> 200, probability in [0,1]",
                                r.status_code == 200 and 0 <= b["fraud_probability"] <= 1,
                                {k: b[k] for k in ("fraud_probability", "decision", "scorer")}))
            checks.append(check("response echoes transaction_id + X-Request-ID header",
                                b["transaction_id"] == payload["transaction_id"] and "x-request-id" in r.headers,
                                r.headers.get("x-request-id")))
            bad = dict(payload); bad.pop("Amount")
            r = c.post("/predict", json=bad); log.append(f"POST /predict (no Amount) -> {r.status_code} {r.text[:160]}")
            checks.append(check("missing field -> 422 INVALID_PAYLOAD",
                                r.status_code == 422 and r.json()["error_code"] == "INVALID_PAYLOAD", r.status_code))
            r = c.post("/predict", json={**payload, "ammount": 1})
            checks.append(check("unknown field -> 422", r.status_code == 422, r.status_code))
            recs = [{k: (v if k == "transaction_id" else float(v)) for k, v in x.items()}
                    for x in read_csv(ROOT / "data" / "sample_unseen.csv")[:50]]
            r = c.post("/predict/batch", json={"transactions": recs}); b = r.json()
            checks.append(check("POST /predict/batch 50 records -> 200, ids in order",
                                r.status_code == 200 and [p["transaction_id"] for p in b["predictions"]]
                                == [x["transaction_id"] for x in recs], f"n={b.get('n')}, {b.get('latency_ms')} ms"))
            mt = c.get("/metrics").json(); log.append(f"GET /metrics -> {mt}")
            checks.append(check("GET /metrics counts requests and errors",
                                mt["requests"] >= 4 and mt["errors_4xx"] >= 2, mt))
    finally:
        proc.terminate(); proc.wait(timeout=10)
    return 0, tidy("\n".join(log)), time.perf_counter() - t0, checks


def s6_batch(_):
    out_csv = REPORTS / "scored_sample.csv"
    rc, out, dt = run([PY, "-m", "serving.predict_batch", "--input", "data/sample_unseen.csv",
                       "--output", str(out_csv), "--id-col", "transaction_id"])
    inp, res = read_csv(ROOT / "data" / "sample_unseen.csv"), read_csv(out_csv)
    rps = re.search(r"-> ([\d.]+) records/sec", out)
    # negative test: an input missing a required column must fail fast with exit 1
    bad = REPORTS / "_bad_input.csv"
    with open(bad, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[k for k in inp[0] if k != "Amount"]); w.writeheader()
        w.writerows([{k: v for k, v in r.items() if k != "Amount"} for r in inp[:5]])
    rc_bad, _, _ = run([PY, "-m", "serving.predict_batch", "--input", str(bad), "--output", str(REPORTS / "_bad_out.csv")])
    bad.unlink(missing_ok=True); (REPORTS / "_bad_out.csv").unlink(missing_ok=True)
    return rc, out, dt, [
        check("exit code 0", rc == 0, rc),
        check("one output row per input row", len(res) == len(inp), f"{len(res)} / {len(inp)}"),
        check("record ids preserved in order", [r["record_id"] for r in res] == [r["transaction_id"] for r in inp]),
        check("valid decisions only", {r["decision"] for r in res} <= {"APPROVE", "REVIEW"},
              f"{sum(r['decision'] == 'REVIEW' for r in res)} REVIEW"),
        check("throughput logged", rps is not None, f"{float(rps.group(1)):,.0f} rec/s" if rps else "-"),
        check("missing required column -> exit code 1 (fail fast)", rc_bad == 1, rc_bad),
    ]


def s7_benchmark(args):
    cmd = [PY, "-m", "serving.benchmark"] + (["-n", "400"] if args.quick else [])
    rc, out, dt = run(cmd, timeout=3600)
    b = json.loads((REPORTS / "benchmark.json").read_text())
    seq = b["B_http_sequential"]
    errs = max(r["error_rate"] for r in b["C_http_concurrency"])
    return rc, out, dt, [
        check("exit code 0", rc == 0, rc),
        check("sequential /predict p99 < 50 ms (SLO)", seq["p99_ms"] < 50,
              f"p50 {seq['p50_ms']:.1f} / p95 {seq['p95_ms']:.1f} / p99 {seq['p99_ms']:.1f} ms"),
        check("0 % errors under 1/8/32 concurrent clients", errs == 0, errs),
        check("batch scoring > 10,000 records/s", b["F_batch_throughput"][-1]["records_per_sec"] > 10_000,
              f"{b['F_batch_throughput'][-1]['records_per_sec']:,.0f} rec/s"),
        check("degraded (fallback) mode p99 < 50 ms", b["E_http_fallback_sequential"]["p99_ms"] < 50,
              f"{b['E_http_fallback_sequential']['p99_ms']:.1f} ms"),
        check("heuristic-only mode p99 < 50 ms", b["E2_http_heuristic_sequential"]["p99_ms"] < 50,
              f"{b['E2_http_heuristic_sequential']['p99_ms']:.1f} ms"),
        check("slow primary: latency budget caps p99 below 100 ms (vs >200 ms without)",
              b["G_fault_injection"]["budget_50ms_no_breaker"]["p99_ms"] < 100 < b["G_fault_injection"]["no_budget"]["p99_ms"],
              f"{b['G_fault_injection']['no_budget']['p99_ms']:.0f} -> {b['G_fault_injection']['budget_50ms_no_breaker']['p99_ms']:.0f} ms"),
        check("latency budget costs < 2 ms at p95 on a healthy model",
              b["H_budget_overhead"]["budget_50ms"]["p95_ms"] - b["H_budget_overhead"]["no_budget"]["p95_ms"] < 2,
              f"p50 {b['H_budget_overhead']['budget_50ms']['p50_ms'] - b['H_budget_overhead']['no_budget']['p50_ms']:+.2f} ms, "
              f"p95 {b['H_budget_overhead']['budget_50ms']['p95_ms'] - b['H_budget_overhead']['no_budget']['p95_ms']:+.2f} ms"),
        check("slow primary: circuit breaker restores p50 < 10 ms",
              b["G_fault_injection"]["budget_50ms_breaker_5"]["p50_ms"] < 10,
              f"p50 {b['G_fault_injection']['budget_50ms_breaker_5']['p50_ms']:.1f} ms"),
    ]


EXPECTED_ROBUSTNESS = {
    "Valid transaction": "200", "Null PCA feature (V14=null)": "200", "All 28 PCA features null": "200",
    "Extreme outlier V10=999": "200", "Huge amount 900,000": "200", "Missing required Amount": "422",
    "Negative Amount": "422", "Non-numeric V1='abc'": "422", "Unknown extra field": "422",
    "Out-of-range V2=1e6": "422", "Empty JSON object": "422", "Malformed JSON body": "422",
    "Primary model disabled (degraded)": "200", "Primary slowed +200 ms (latency budget)": "200",
    "Both models down (heuristic rule)": "200", "All scorers down": "503",
}


def s8_robustness(_):
    rc, out, dt = run([PY, "-m", "serving.robustness"])
    rows = {r["case"]: r for r in read_csv(REPORTS / "robustness.csv")}
    wrong = {k: rows.get(k, {}).get("status") for k, v in EXPECTED_ROBUSTNESS.items() if rows.get(k, {}).get("status") != v}
    return rc, out, dt, [
        check("exit code 0", rc == 0, rc),
        check(f"{len(EXPECTED_ROBUSTNESS)} edge cases return the expected HTTP status", not wrong, wrong or "all match"),
        check("all-null record routed to REVIEW (low confidence)", rows["All 28 PCA features null"]["outcome"] == "REVIEW"),
        check("outliers clipped and flagged, not rejected",
              "clipped_outlier" in rows["Extreme outlier V10=999"]["warnings"]),
        check("degraded mode served by fallback", "fallback" in rows["Primary model disabled (degraded)"]["warnings"]),
        check("slow primary answered by fallback within budget",
              "scorer=fallback" in rows["Primary slowed +200 ms (latency budget)"]["warnings"],
              rows["Primary slowed +200 ms (latency budget)"]["warnings"]),
        check("both models down -> heuristic rule still answers (200)",
              "scorer=heuristic" in rows["Both models down (heuristic rule)"]["warnings"]),
    ]


def s9_drift(_):
    rc, out, dt = run([PY, "-m", "monitoring.simulate_drift"])
    d = {r["scenario"]: r for r in read_csv(REPORTS / "drift_scenarios.csv")}
    # CLI contract: build a rolling reference from one half of the unseen sample, check the other half
    rows = read_csv(ROOT / "data" / "sample_unseen.csv")
    a_csv, b_csv, c_csv, ref = (REPORTS / f"_{n}" for n in ("ref_half.csv", "cur_half.csv", "shift_half.csv", "ref.json"))
    for path, part, shift in ((a_csv, rows[::2], 0), (b_csv, rows[1::2], 0), (c_csv, rows[1::2], 3)):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader()
            w.writerows([{**r, "V14": float(r["V14"]) + shift} for r in part])
    run([PY, "-m", "monitoring.drift", "--build-reference", str(a_csv), "--output", str(ref)])
    rc_ok, _, _ = run([PY, "-m", "monitoring.drift", "--input", str(b_csv), "--reference", str(ref)])
    rc_shift, _, _ = run([PY, "-m", "monitoring.drift", "--input", str(c_csv), "--reference", str(ref)])
    for p in (a_csv, b_csv, c_csv, ref):
        p.unlink(missing_ok=True)
    return rc, out, dt, [
        check("exit code 0", rc == 0, rc),
        check("clean test window: 0 ALERT vs rolling reference", d["test_window"]["rolling_ref_alerts"] == "0"),
        check("training reference exposes real day-over-day shift",
              int(d["test_window"]["train_ref_alerts"]) > 0, d["test_window"]["train_ref_alerted"]),
        check("Amount x1.5 detected (WARN)", "Amount:WARN" in d["amount_inflation_x1.5"]["rolling_flagged"]),
        check("V14 +1 sd detected (ALERT)", "V14:ALERT" in d["v14_shift_+1sd"]["rolling_flagged"]),
        check("20 % null outage detected (null-rate ALERT)", int(d["null_outage_20pct"]["rolling_ref_alerts"]) >= 28),
        check("drift CLI exit 0 on same-distribution window", rc_ok == 0, rc_ok),
        check("drift CLI exit 2 (page) on shifted window", rc_shift == 2, rc_shift),
    ]


STEPS = [
    ("S0", "Environment & dependency check", "pip install -r requirements.txt", s0_environment),
    ("S1", "Data ingestion, cleaning & leak-free split", "python -m src.data_pipeline", s1_data),
    ("S2", "Training, model selection & artifact export", "python -m src.train", s2_train),
    ("S3", "Held-out test evaluation + anomaly comparison", "python -m src.evaluate && python -m src.anomaly", s3_evaluate),
    ("S4", "Unit & integration tests", "python -m pytest -q", s4_tests),
    ("S5", "Online serving (FastAPI) smoke test", "uvicorn serving.app:app --port 8000", s5_api),
    ("S6", "Batch scoring CLI", "python -m serving.predict_batch --input ... --output ... --id-col transaction_id", s6_batch),
    ("S7", "Latency & throughput benchmark", "python -m serving.benchmark", s7_benchmark),
    ("S8", "Robustness / edge-case matrix", "python -m serving.robustness", s8_robustness),
    ("S9", "Drift monitoring experiment + CLI", "python -m monitoring.simulate_drift", s9_drift),
]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="shorter benchmark (400 requests per experiment)")
    ap.add_argument("--only", nargs="*", help="run only these step ids, e.g. --only S4 S5")
    args = ap.parse_args(argv)
    REPORTS.mkdir(exist_ok=True)
    results = []
    for sid, name, cmd, fn in STEPS:
        if args.only and sid not in args.only:
            continue
        print(f"[{sid}] {name} ...", flush=True)
        try:
            rc, out, dt, checks = fn(args)
        except Exception as e:  # a crashed step is a failed step, never a silent skip
            rc, out, dt, checks = 1, repr(e), 0.0, [check("step ran without exception", False, repr(e))]
        ok = all(c["passed"] for c in checks)
        tail = tidy("\n".join(out.strip().splitlines()[-12:]))
        results.append({"id": sid, "name": name, "command": cmd, "passed": ok, "seconds": round(dt, 1),
                        "checks": checks, "output_tail": tail})
        print(f"     {'PASS' if ok else 'FAIL'}  ({sum(c['passed'] for c in checks)}/{len(checks)} checks, {dt:.1f}s)")
        for c in checks:
            if not c["passed"]:
                print(f"       ✗ {c['check']}: {c['detail']}")

    summary = {"run_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "python": platform.python_version(), "platform": platform.platform(), "quick": args.quick,
               "steps_passed": sum(r["passed"] for r in results), "steps_total": len(results),
               "checks_passed": sum(c["passed"] for r in results for c in r["checks"]),
               "checks_total": sum(len(r["checks"]) for r in results), "steps": results}
    (REPORTS / "validation_report.json").write_text(json.dumps(summary, indent=2))
    _write_markdown(summary)
    print(f"\n{summary['steps_passed']}/{summary['steps_total']} steps, "
          f"{summary['checks_passed']}/{summary['checks_total']} checks passed -> reports/VALIDATION_REPORT.md")
    return 0 if summary["checks_passed"] == summary["checks_total"] else 1


def _write_markdown(s: dict) -> None:
    L = ["# System validation report", "",
         f"Generated by `python -m scripts.validate_system{' --quick' if s['quick'] else ''}` at {s['run_at_utc']} "
         f"(Python {s['python']}, {s['platform']}).", "",
         f"**Result: {s['steps_passed']}/{s['steps_total']} steps and {s['checks_passed']}/{s['checks_total']} checks passed.**", "",
         "| Step | Name | Result | Checks | Time (s) |", "|---|---|---|---|---|"]
    for r in s["steps"]:
        L.append(f"| {r['id']} | {r['name']} | {'✅ PASS' if r['passed'] else '❌ FAIL'} | "
                 f"{sum(c['passed'] for c in r['checks'])}/{len(r['checks'])} | {r['seconds']} |")
    for r in s["steps"]:
        L += ["", f"## {r['id']} · {r['name']}", "", f"Command: `{r['command']}`", "",
              "| Check | Result | Detail |", "|---|---|---|"]
        for c in r["checks"]:
            det = c["detail"].replace("|", "/").replace("\n", " ")
            L.append(f"| {c['check']} | {'✅' if c['passed'] else '❌'} | {det[:140]} |")
        if r["output_tail"]:
            L += ["", "<details><summary>Output (last lines)</summary>", "", "```", r["output_tail"], "```", "</details>"]
    (REPORTS / "VALIDATION_REPORT.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    sys.exit(main())
