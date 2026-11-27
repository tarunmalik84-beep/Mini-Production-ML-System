"""Data / prediction drift detection: PSI + KS effect size + null-rate.

Two references are used (see report §5):
  * TRAINING reference  (artifacts/drift_reference.json, built by src/train.py)
      -> "lineage drift": how far live data has moved from what the model learned.
  * ROLLING reference   (previous stable production window, rebuilt daily/weekly)
      -> operational alerting: what changed *recently*.
Measured on this dataset, the training reference flags genuine day-over-day
covariate shift in several PCA features (V1, V3, ...) that does NOT hurt
the model (score PSI ~0.01, PR-AUC stable), whereas the rolling reference
raises 0 alerts on the clean test window and still catches injected changes.

Usage:
    python -m monitoring.drift --input window.csv [--reference ref.json] [--scores-col fraud_probability]
    python -m monitoring.drift --build-reference stable_window.csv --output ref.json
Exit code 2 if any ALERT (lets a scheduler / CI page someone).
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.config import PCA_FEATURES, REFERENCE_FILE

log = logging.getLogger("drift")

N_BINS = 10
KS_SAMPLE = 5000
EPS = 1e-4
PSI_WARN, PSI_ALERT = 0.10, 0.25        # industry-standard PSI bands
KS_WARN = 0.10                          # KS statistic (effect size; p-values are ~0 at this n)
NULL_WARN, NULL_ALERT = 0.005, 0.02     # share of missing values per feature
FEATURES = ["Amount", *PCA_FEATURES]
SCORE_EDGES = [0.0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 0.6, 1.0 + 1e-9]


def psi(expected, actual) -> float:
    e = np.clip(np.asarray(expected, float), EPS, None)
    a = np.clip(np.asarray(actual, float), EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def _props(x: np.ndarray, edges) -> np.ndarray:
    x = x[~np.isnan(x)]
    c, _ = np.histogram(x, bins=np.asarray(edges, float))
    return c / max(c.sum(), 1)


def _enc(edges):  # JSON has no inf
    return [("inf" if e > 0 else "-inf") if not np.isfinite(e) else float(e) for e in edges]


def _dec(edges):
    return np.array([np.inf if e == "inf" else -np.inf if e == "-inf" else e for e in edges], float)


def build_reference(X: pd.DataFrame, scores: np.ndarray | None = None, seed: int = 42) -> dict:
    """Decile bin edges + expected proportions + KS sample for every monitored signal."""
    rng = np.random.default_rng(seed)
    ref = {"n": int(len(X)), "features": {}}
    for f in FEATURES:
        x = pd.to_numeric(X[f], errors="coerce").to_numpy(dtype=float)
        x = x[~np.isnan(x)]
        edges = np.unique(np.quantile(x, np.linspace(0, 1, N_BINS + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
        ref["features"][f] = {"edges": _enc(edges), "expected": _props(x, edges).tolist(),
                              "sample": rng.choice(x, min(KS_SAMPLE, len(x)), replace=False).round(5).tolist()}
    if scores is not None:
        ref["score"] = {"edges": SCORE_EDGES, "expected": _props(np.asarray(scores, float), SCORE_EDGES).tolist()}
    return ref


def drift_report(window: pd.DataFrame, reference: dict | None = None,
                 scores: np.ndarray | None = None) -> pd.DataFrame:
    """One row per monitored signal: psi, ks_stat, null_rate, status (OK/WARN/ALERT)."""
    ref = reference or json.loads(REFERENCE_FILE.read_text())
    rows = []
    for f, r in ref["features"].items():
        x = pd.to_numeric(window[f], errors="coerce").to_numpy(dtype=float)
        ok = x[~np.isnan(x)]
        rows.append({"feature": f, "psi": psi(r["expected"], _props(x, _dec(r["edges"]))),
                     "ks_stat": float(ks_2samp(np.asarray(r["sample"]), ok).statistic) if len(ok) else np.nan,
                     "null_rate": float(np.isnan(x).mean())})
    if scores is not None and "score" in ref:
        rows.append({"feature": "__score__", "psi": psi(ref["score"]["expected"], _props(np.asarray(scores, float),
                                                                                       ref["score"]["edges"])),
                     "ks_stat": np.nan, "null_rate": float(np.isnan(scores).mean())})
    out = pd.DataFrame(rows)
    alert = (out.psi >= PSI_ALERT) | (out.null_rate >= NULL_ALERT)
    warn = (out.psi >= PSI_WARN) | (out.ks_stat >= KS_WARN) | (out.null_rate >= NULL_WARN)
    out["status"] = np.select([alert, warn], ["ALERT", "WARN"], "OK")
    out["reason"] = np.select([out.null_rate >= NULL_ALERT, out.psi >= PSI_ALERT,
                               out.psi >= PSI_WARN, out.ks_stat >= KS_WARN, out.null_rate >= NULL_WARN],
                              ["null_rate", "psi", "psi", "ks", "null_rate"], "")
    order = out.status.map({"ALERT": 0, "WARN": 1, "OK": 2})
    return out.assign(_o=order).sort_values(["_o", "psi"], ascending=[True, False]).drop(columns="_o").reset_index(drop=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", help="CSV window of raw transactions to check")
    ap.add_argument("--reference", default=str(REFERENCE_FILE), help="reference JSON (default: training ref)")
    ap.add_argument("--scores-col", default=None, help="optional column holding model scores")
    ap.add_argument("--build-reference", metavar="CSV", help="build a rolling reference from a stable window")
    ap.add_argument("--output", default=None, help="report CSV, or reference JSON with --build-reference")
    args = ap.parse_args(argv)
    if not (args.input or args.build_reference):
        ap.error("one of --input or --build-reference is required")
    if args.build_reference and not args.output:
        ap.error("--build-reference needs --output <ref.json>")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    if args.build_reference:
        df = pd.read_csv(args.build_reference)
        sc = df[args.scores_col].to_numpy(float) if args.scores_col else None
        Path(args.output).write_text(json.dumps(build_reference(df, sc)))
        log.info("reference written to %s", args.output)
        return 0
    df = pd.read_csv(args.input)
    scores = df[args.scores_col].to_numpy(dtype=float) if args.scores_col else None
    rep = drift_report(df, json.loads(Path(args.reference).read_text()), scores)
    print(rep.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    if args.output:
        rep.to_csv(args.output, index=False)
    n_alert = int((rep.status == "ALERT").sum())
    log.info("%d ALERT / %d WARN signals", n_alert, int((rep.status == "WARN").sum()))
    return 2 if n_alert else 0


if __name__ == "__main__":
    sys.exit(main())
