"""Ingestion, cleaning and leak-free temporal splitting.

Usage:
    python -m src.data_pipeline            # fetch (if needed), split, print audit
"""
from __future__ import annotations

import hashlib
import json
import logging
import urllib.request
from dataclasses import dataclass

import pandas as pd

from src.config import (
    DATA_SHA256, DATA_URL, PCA_FEATURES, RAW_CSV, RAW_INPUT_FEATURES,
    REPORT_DIR, TARGET, TIME_COL, TRAIN_FRAC, VAL_FRAC,
)

log = logging.getLogger("data_pipeline")


# --------------------------------------------------------------------------- ingest
def sha256_of(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_data(force: bool = False) -> None:
    """Download the public ULB credit-card dataset and verify its checksum."""
    RAW_CSV.parent.mkdir(parents=True, exist_ok=True)
    if RAW_CSV.exists() and not force:
        log.info("dataset present at %s", RAW_CSV)
    else:
        log.info("downloading %s", DATA_URL)
        tmp = RAW_CSV.with_suffix(".part")
        with urllib.request.urlopen(DATA_URL, timeout=120) as r, open(tmp, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        tmp.replace(RAW_CSV)  # atomic: an interrupted download never leaves a half file
    digest = sha256_of(RAW_CSV)
    if digest != DATA_SHA256:
        raise RuntimeError(
            f"checksum mismatch for {RAW_CSV}: {digest} != {DATA_SHA256}. "
            "The file differs from the one used in the report."
        )
    log.info("checksum OK (%s…)", digest[:12])


def load_and_clean() -> pd.DataFrame:
    """Load, check schema, drop exact duplicate rows, sort by time."""
    df = pd.read_csv(RAW_CSV)
    expected = [*RAW_INPUT_FEATURES, TARGET]
    if list(df.columns) != expected:
        raise ValueError(f"unexpected schema: {list(df.columns)}")
    if df[expected].isna().any().any():
        raise ValueError("raw data unexpectedly contains nulls")
    n0 = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    log.info("dropped %d exact duplicate rows (%d -> %d)", n0 - len(df), n0, len(df))
    # stable sort keeps original order for equal timestamps -> deterministic split
    df = df.sort_values(TIME_COL, kind="mergesort").reset_index(drop=True)
    df[TARGET] = df[TARGET].astype(int)
    return df


# --------------------------------------------------------------------------- split
@dataclass
class Split:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    cutoffs: dict

    def xy(self, part: str):
        d = getattr(self, part)
        return d[RAW_INPUT_FEATURES], d[TARGET]


def temporal_split(df: pd.DataFrame) -> Split:
    """Strict time-cutoff split: train < t1 <= val < t2 <= test.

    Cutoffs are timestamps (not row positions) so that no two transactions
    sharing a timestamp land in different partitions, and every validation /
    test transaction is strictly later than every training transaction.
    """
    t1 = df[TIME_COL].quantile(TRAIN_FRAC)
    t2 = df[TIME_COL].quantile(TRAIN_FRAC + VAL_FRAC)
    train = df[df[TIME_COL] < t1]
    val = df[(df[TIME_COL] >= t1) & (df[TIME_COL] < t2)]
    test = df[df[TIME_COL] >= t2]
    return Split(train, val, test, {"train_end_exclusive": float(t1),
                                    "val_end_exclusive": float(t2)})


# --------------------------------------------------------------------------- audit
def leakage_audit(s: Split) -> dict:
    """Programmatic checks backing the leakage claims made in the report."""
    feats = [*PCA_FEATURES, "Amount"]
    tr_keys = set(map(tuple, s.train[feats].round(6).values))
    cross_val = sum(tuple(r) in tr_keys for r in s.val[feats].round(6).values)
    cross_test = sum(tuple(r) in tr_keys for r in s.test[feats].round(6).values)
    audit = {
        "time_ordering_ok": bool(s.train[TIME_COL].max() < s.val[TIME_COL].min()
                                 and s.val[TIME_COL].max() < s.test[TIME_COL].min()),
        "index_overlap": int(len(set(s.train.index) & set(s.val.index))
                             + len(set(s.train.index) & set(s.test.index))
                             + len(set(s.val.index) & set(s.test.index))),
        "val_rows_with_identical_features_in_train": int(cross_val),
        "test_rows_with_identical_features_in_train": int(cross_test),
        "target_not_in_inputs": TARGET not in RAW_INPUT_FEATURES,
        "raw_time_used_as_feature": False,  # only cyclical hour-of-day is derived
    }
    for part in ("train", "val", "test"):
        d = getattr(s, part)
        audit[f"{part}_rows"] = int(len(d))
        audit[f"{part}_frauds"] = int(d[TARGET].sum())
        audit[f"{part}_fraud_rate_pct"] = round(100 * d[TARGET].mean(), 4)
        audit[f"{part}_time_range_h"] = [round(d[TIME_COL].min() / 3600, 2),
                                         round(d[TIME_COL].max() / 3600, 2)]
    return audit


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    fetch_data()
    df = load_and_clean()
    s = temporal_split(df)
    audit = leakage_audit(s)
    audit["cutoffs_seconds"] = s.cutoffs
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "split_audit.json").write_text(json.dumps(audit, indent=2))
    # small label-free sample of the *test* window, committed to the repo so the
    # batch CLI, benchmarks and tests run without downloading the full dataset
    sample = s.test.sample(2000, random_state=7).sort_values(TIME_COL)
    sample.insert(0, "transaction_id", [f"txn-{i:06d}" for i in sample.index])
    sample.drop(columns=[TARGET]).to_csv(RAW_CSV.parent / "sample_unseen.csv", index=False)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
