"""Empirical latency / throughput profiling.

Usage:
    python -m serving.benchmark                 # spawns its own uvicorn servers
    python -m serving.benchmark --url http://host:8000 --skip-fallback   # existing service

Experiments
  A. in-process model latency (no HTTP): single-record predict_proba
  B. HTTP /predict latency, sequential (N requests, keep-alive client)
  C. HTTP /predict under concurrency 1 / 8 / 32 (thread pool): p50/p95/p99 + req/s
  D. HTTP /predict/batch with 100 and 1000 records per call
  E. degraded mode (FORCE_FALLBACK=1): fallback-model latency
  E2. heuristic-only mode (FORCE_HEURISTIC=1): rule latency
  F. offline batch throughput (records/sec) for the CLI scoring path
  G. fault injection (in-process): primary slowed by +200 ms, with/without the
     latency budget and circuit breaker
  H. cost of the latency budget on a healthy model: two servers (budget off / on),
     requests interleaved so machine noise hits both equally
Results -> reports/benchmark.json and reports/figures/latency_*.png
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import numpy as np
import pandas as pd

from src.config import FIG_DIR, RAW_CSV, RAW_INPUT_FEATURES, REPORT_DIR, ROOT

SAMPLE = ROOT / "data" / "sample_unseen.csv"


def pct(ms) -> dict:
    a = np.asarray(ms, dtype=float)
    return {"n": int(len(a)), "mean_ms": float(a.mean()), "p50_ms": float(np.percentile(a, 50)),
            "p95_ms": float(np.percentile(a, 95)), "p99_ms": float(np.percentile(a, 99)),
            "max_ms": float(a.max())}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); return s.getsockname()[1]


OVERRIDES = ("LATENCY_BUDGET_MS", "FORCE_FALLBACK", "FORCE_HEURISTIC", "BREAKER_FAILURES", "BREAKER_COOLDOWN_S")


def start_server(env_extra: dict | None = None) -> tuple[subprocess.Popen, str]:
    port = free_port()
    # benchmark the standard configuration unless an experiment overrides it explicitly
    env = {k: v for k, v in os.environ.items() if k not in OVERRIDES}
    env.update(env_extra or {})
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "serving.app:app", "--port", str(port),
                             "--workers", "1", "--log-level", "warning", "--no-access-log"],
                            cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    url = f"http://127.0.0.1:{port}"
    for _ in range(100):
        try:
            if httpx.get(url + "/health", timeout=1).status_code in (200, 503):
                return proc, url
        except httpx.HTTPError:
            time.sleep(0.2)
    proc.kill(); raise RuntimeError("server did not start")


def sequential(url: str, payloads: list[dict], n: int, warmup: int = 50) -> tuple[dict, int]:
    lat, errors = [], 0
    with httpx.Client(base_url=url, timeout=10) as c:
        for i in range(warmup):
            c.post("/predict", json=payloads[i % len(payloads)])
        for i in range(n):
            t0 = time.perf_counter()
            r = c.post("/predict", json=payloads[i % len(payloads)])
            lat.append((time.perf_counter() - t0) * 1000)
            errors += r.status_code != 200
    return pct(lat), errors


def concurrent(url: str, payloads: list[dict], n: int, workers: int) -> dict:
    per = n // workers

    def run(w):
        out, err = [], 0
        with httpx.Client(base_url=url, timeout=30) as c:
            for i in range(per):
                t0 = time.perf_counter()
                r = c.post("/predict", json=payloads[(w * per + i) % len(payloads)])
                out.append((time.perf_counter() - t0) * 1000); err += r.status_code != 200
        return out, err

    t0 = time.perf_counter()
    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(run, range(workers)))
    wall = time.perf_counter() - t0
    lat = [x for r in res for x in r[0]]; errs = sum(r[1] for r in res)
    return {"concurrency": workers, **pct(lat), "throughput_rps": len(lat) / wall,
            "error_rate": errs / len(lat)}


def batch_calls(url: str, records: list[dict], size: int, reps: int = 30) -> dict:
    lat = []
    body = {"transactions": records[:size]}
    with httpx.Client(base_url=url, timeout=60) as c:
        c.post("/predict/batch", json=body)
        for _ in range(reps):
            t0 = time.perf_counter(); r = c.post("/predict/batch", json=body)
            lat.append((time.perf_counter() - t0) * 1000); assert r.status_code == 200
    p = pct(lat)
    return {"batch_size": size, **p, "records_per_sec": size / (p["p50_ms"] / 1000)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=None, help="benchmark an already-running service")
    ap.add_argument("-n", type=int, default=2000, help="requests per HTTP experiment")
    ap.add_argument("--skip-fallback", action="store_true")
    args = ap.parse_args(argv)
    for k in OVERRIDES:                       # in-process experiments use the standard config too
        os.environ.pop(k, None)

    sample = pd.read_csv(SAMPLE)
    records = sample[["transaction_id", *RAW_INPUT_FEATURES]].to_dict(orient="records")
    out = {"host": {"python": platform.python_version(), "machine": platform.machine(),
                    "cpus": os.cpu_count(), "platform": platform.platform()}, "n_requests": args.n}

    # A. in-process model latency
    from serving.model_service import ModelService
    svc = ModelService(); X = sample[RAW_INPUT_FEATURES]
    for i in range(50): svc.score(X.iloc[[i]])
    lat = []
    for i in range(args.n):
        t0 = time.perf_counter(); svc.score(X.iloc[[i % len(X)]]); lat.append((time.perf_counter() - t0) * 1000)
    out["A_in_process_single"] = pct(lat); print("A", out["A_in_process_single"])

    procs = []
    try:
        if args.url:
            url = args.url
        else:
            p, url = start_server(); procs.append(p)
        out["B_http_sequential"], errs = sequential(url, records, args.n)
        out["B_http_sequential"]["errors"] = errs; print("B", out["B_http_sequential"])
        out["C_http_concurrency"] = []
        for w in (1, 8, 32):
            m0 = httpx.get(url + "/metrics").json()
            r = concurrent(url, records, args.n, w)
            m1 = httpx.get(url + "/metrics").json()
            served = m1["requests"] - m0["requests"]
            r["degraded_share"] = ((m1["fallback"] - m0["fallback"]) + (m1["heuristic"] - m0["heuristic"])) / max(served, 1)
            r["primary_timeouts"] = m1["primary_timeouts"] - m0["primary_timeouts"]
            out["C_http_concurrency"].append(r)
        for r in out["C_http_concurrency"]: print("C", r)
        out["D_http_batch"] = [batch_calls(url, records, s) for s in (100, 1000)]
        for r in out["D_http_batch"]: print("D", r)
        if not args.skip_fallback and not args.url:
            p2, url2 = start_server({"FORCE_FALLBACK": "1"}); procs.append(p2)
            out["E_http_fallback_sequential"], _ = sequential(url2, records, args.n)
            print("E", out["E_http_fallback_sequential"])
            p3, url3 = start_server({"FORCE_HEURISTIC": "1"}); procs.append(p3)
            out["E2_http_heuristic_sequential"], _ = sequential(url3, records, args.n)
            print("E2", out["E2_http_heuristic_sequential"])
    finally:
        for p in procs:
            p.terminate(); p.wait(timeout=10)

    # F. offline batch throughput
    from serving.predict_batch import score_frame
    full = pd.read_csv(RAW_CSV) if RAW_CSV.exists() else pd.concat([sample] * 50, ignore_index=True)
    full = full.drop(columns=["Class"], errors="ignore")
    svc_batch = ModelService(n_threads=os.cpu_count() or 1)
    rows = []
    for size in (1_000, 10_000, 100_000, len(full)):
        chunk = full.head(size); score_frame(svc_batch, chunk.head(100), None)
        ts = []
        for _ in range(3):
            t0 = time.perf_counter(); score_frame(svc_batch, chunk, None); ts.append(time.perf_counter() - t0)
        rows.append({"records": int(size), "seconds_median": float(np.median(ts)),
                     "records_per_sec": float(size / np.median(ts))})
        print("F", rows[-1])
    out["F_batch_throughput"] = rows

    if not args.url:
        out["H_budget_overhead"] = budget_ab(records, args.n)
        print("H", out["H_budget_overhead"])
    out["G_fault_injection"] = fault_injection(X, n=min(args.n, 300))
    for k, v in out["G_fault_injection"].items():
        print("G", k, v)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "benchmark.json").write_text(json.dumps(out, indent=2))
    _plot(out)
    return 0


def budget_ab(records: list[dict], n: int) -> dict:
    pa, ua = start_server({"LATENCY_BUDGET_MS": "0"})
    pb, ub = start_server({"LATENCY_BUDGET_MS": "50"})
    try:
        la, lb = [], []
        with httpx.Client(base_url=ua, timeout=10) as ca, httpx.Client(base_url=ub, timeout=10) as cb:
            for i in range(50):
                ca.post("/predict", json=records[i]); cb.post("/predict", json=records[i])
            for i in range(n):
                x = records[i % len(records)]
                order = ((ca, la), (cb, lb)) if i % 2 else ((cb, lb), (ca, la))
                for c, lat in order:
                    t0 = time.perf_counter(); c.post("/predict", json=x); lat.append((time.perf_counter() - t0) * 1000)
        return {"no_budget": pct(la), "budget_50ms": pct(lb)}
    finally:
        for p in (pa, pb):
            p.terminate(); p.wait(timeout=10)


class _SlowPrimary:
    """Fault injection: the real model behind an artificial delay (simulates a sick
    model host, CPU starvation or a pathological build). Test-only, never in serving code."""
    def __init__(self, inner, delay_s):
        self.inner, self.delay_s, self.named_steps = inner, delay_s, inner.named_steps

    def predict_proba(self, X):
        time.sleep(self.delay_s)
        return self.inner.predict_proba(X)


def fault_injection(X: pd.DataFrame, n: int = 300, delay_ms: float = 200.0) -> dict:
    from serving.model_service import ModelService
    res = {}
    for name, budget, failures in [("no_budget", None, 10**9), ("budget_50ms_no_breaker", 50.0, 10**9),
                                   ("budget_50ms_breaker_5", 50.0, 5)]:
        svc = ModelService(latency_budget_ms=budget, breaker_failures=failures, breaker_cooldown_s=3600)
        svc.primary = _SlowPrimary(svc.primary, delay_ms / 1000)
        lat, scorers = [], []
        for i in range(n):
            t0 = time.perf_counter(); r = svc.score(X.iloc[[i % len(X)]])
            lat.append((time.perf_counter() - t0) * 1000); scorers.append(r.scorer)
        res[name] = {**pct(lat), "share_primary": scorers.count("primary") / n,
                     "share_fallback": scorers.count("fallback") / n, "injected_delay_ms": delay_ms}
    return res


def _plot(out: dict) -> None:
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.dpi": 150})
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    c = out["C_http_concurrency"]
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    x = np.arange(len(c)); w = 0.26
    for k, (key, col) in enumerate([("p50_ms", "#9dc3e6"), ("p95_ms", "#2e75b6"), ("p99_ms", "#1f4e79")]):
        vals = [r[key] for r in c]
        ax.bar(x + (k - 1) * w, vals, w, color=col, label=key.split("_")[0])
        for xi, v in zip(x, vals):
            ax.text(xi + (k - 1) * w, v, f"{v:.1f}", ha="center", va="bottom", fontsize=6.5)
    ax.set_xticks(x, [f"{r['concurrency']} clients\n{r['throughput_rps']:.0f} req/s" for r in c])
    ax.set(ylabel="Latency (ms)", title="/predict latency under load (1 uvicorn worker)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(FIG_DIR / "latency_concurrency.png"); plt.close(fig)

    g = out.get("G_fault_injection")
    if g:
        labels = {"no_budget": "no budget", "budget_50ms_no_breaker": "50 ms budget",
                  "budget_50ms_breaker_5": "budget +\nbreaker"}
        fig, ax = plt.subplots(figsize=(4.0, 2.8))
        x = np.arange(len(g)); w = 0.36
        for k, (key, col) in enumerate([("p50_ms", "#9dc3e6"), ("p99_ms", "#1f4e79")]):
            vals = [v[key] for v in g.values()]
            ax.bar(x + (k - 0.5) * w, vals, w, color=col, label=key.split("_")[0])
            for xi, v in zip(x, vals):
                ax.text(xi + (k - 0.5) * w, v + 3, f"{v:.0f}", ha="center", fontsize=7)
        ax.set_xticks(x, [labels[k] for k in g])
        ax.set(ylabel="Latency (ms)", title="Primary slowed by +200 ms (fault injection)")
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout(); fig.savefig(FIG_DIR / "fault_injection.png"); plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
