"""Refresh the measured numbers in README.md from reports/ (run after the benchmark).

    python docs/sync_readme.py
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
bm = json.loads((ROOT / "reports" / "benchmark.json").read_text())
val = json.loads((ROOT / "reports" / "validation_report.json").read_text())
B, G = bm["B_http_sequential"], bm["G_fault_injection"]
F = bm["F_batch_throughput"][-1]["records_per_sec"]
p = ROOT / "README.md"
s = p.read_text()
subs = [
    (r"\| API latency, 1 client \(p50 / p95 / p99\) \| .*? \|\n",
     f"| API latency, 1 client (p50 / p95 / p99) | **{B['p50_ms']:.1f} / {B['p95_ms']:.1f} / {B['p99_ms']:.1f} ms** |\n"),
    (r"\| Batch throughput \| .*? \|\n", f"| Batch throughput | ~{F / 1000:.0f},000 records/s |\n"),
    (r"\| Slow-model fault \(\+200 ms\) \| .*? \|\n",
     f"| Slow-model fault (+200 ms) | p99 {G['no_budget']['p99_ms']:.0f} ms → **{G['budget_50ms_no_breaker']['p99_ms']:.0f} ms** "
     f"with 50 ms budget; p50 {G['budget_50ms_breaker_5']['p50_ms']:.1f} ms once the circuit breaker opens |\n"),
    (r"\*\*\d+/\d+ steps, \d+/\d+ checks pass\*\*",
     f"**{val['steps_passed']}/{val['steps_total']} steps, {val['checks_passed']}/{val['checks_total']} checks pass**"),
    (r"(\| 1 · LightGBM \(primary\) \| [^|]*\| )p99 ≈ [\d.]+ ms \|", rf"\g<1>p99 ≈ {B['p99_ms']:.0f} ms |"),
]
for pat, rep in subs:
    s, n = re.subn(pat, rep, s)
    if n != 1:
        raise SystemExit(f"README pattern not found exactly once: {pat}")
p.write_text(s)
print("README numbers synced from reports/")
