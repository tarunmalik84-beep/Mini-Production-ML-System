"""Batch scoring CLI: unseen CSV in -> scored CSV out (with record ids).

Usage:
    python -m serving.predict_batch --input data/sample_unseen.csv --output reports/scored.csv
                                    [--id-col transaction_id] [--chunk-size 50000]

* validates the input columns up front (exit code 1 on schema errors)
* scores in vectorised chunks so memory stays bounded for large files
* rows with non-numeric values are not dropped: they are imputed and flagged
* logs throughput (records/sec) and the scorer used (primary / fallback)
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time

import pandas as pd

from serving.model_service import ModelService, ScoringUnavailable
from src.config import RAW_INPUT_FEATURES

log = logging.getLogger("predict_batch")


def score_frame(service: ModelService, df: pd.DataFrame, id_col: str | None) -> pd.DataFrame:
    X = df[RAW_INPUT_FEATURES].apply(pd.to_numeric, errors="coerce")
    res = service.score(X)
    out = pd.DataFrame({
        "record_id": df[id_col].values if id_col else df.index.values,
        "fraud_probability": res.proba.round(6),
        "is_fraud": res.flags.astype(int),
        "decision": ["REVIEW" if f else "APPROVE" for f in res.flags],
        "scorer": res.scorer,
        "warnings": [";".join(w) for w in res.warnings],
    })
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Batch fraud scoring")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--id-col", default=None, help="column with record ids (default: row index)")
    ap.add_argument("--chunk-size", type=int, default=50_000)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

    service = ModelService(n_threads=os.cpu_count() or 1)
    log.info("service status=%s model_version=%s", service.status, service.model_version)
    t0 = time.perf_counter(); n = 0; first = True
    try:
        for chunk in pd.read_csv(args.input, chunksize=args.chunk_size):
            missing = [c for c in RAW_INPUT_FEATURES if c not in chunk.columns]
            if missing or (args.id_col and args.id_col not in chunk.columns):
                log.error("input schema error, missing columns: %s", missing or [args.id_col])
                return 1
            scored = score_frame(service, chunk, args.id_col)
            scored.to_csv(args.output, mode="w" if first else "a", header=first, index=False)
            first = False; n += len(chunk)
            log.info("scored %d rows (%d flagged, scorer=%s)", n, int(scored.is_fraud.sum()), scored.scorer.iat[0])
    except ScoringUnavailable as e:
        log.error("scoring unavailable: %s", e)
        return 3
    dt = time.perf_counter() - t0
    log.info("DONE %d records in %.2fs -> %.0f records/sec, output=%s", n, dt, n / dt if dt else 0, args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
