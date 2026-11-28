"""Anomaly-detection view of the problem: unsupervised Isolation Forest vs the
supervised classifier, and whether blending the two helps.

Usage:
    python -m src.anomaly          # -> reports/anomaly_results.json, figures/anomaly_pr.png

Protocol (same leak-free discipline as train.py):
  * Isolation Forest is fitted on TRAIN features only, *without labels*
    (it would also work where no fraud labels exist yet, e.g. a new market).
  * The blend weight w in  w*rank(LightGBM) + (1-w)*rank(IForest)  is chosen on VALIDATION.
  * TEST is scored once.
"""
from __future__ import annotations

import json
import logging
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import rankdata
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.pipeline import Pipeline

from src.config import FIG_DIR, METADATA_FILE, PIPELINE_FILE, RANDOM_STATE, REPORT_DIR
from src.data_pipeline import load_and_clean, temporal_split
from src.features import FraudFeatureBuilder

log = logging.getLogger("anomaly")


def make_iforest() -> Pipeline:
    return Pipeline([
        ("features", FraudFeatureBuilder()),
        ("impute", SimpleImputer(strategy="median")),
        ("iforest", IsolationForest(n_estimators=300, max_samples=4096, contamination="auto",
                                    random_state=RANDOM_STATE, n_jobs=-1)),
    ])


def anomaly_score(pipe: Pipeline, X) -> np.ndarray:
    return -pipe.score_samples(X)          # higher = more anomalous


def blend(p_sup: np.ndarray, s_anom: np.ndarray, w: float) -> np.ndarray:
    n = len(p_sup)
    return w * rankdata(p_sup) / n + (1 - w) * rankdata(s_anom) / n


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    split = temporal_split(load_and_clean())
    (Xtr, _), (Xva, yva), (Xte, yte) = split.xy("train"), split.xy("val"), split.xy("test")
    yva, yte = yva.to_numpy(), yte.to_numpy()

    t0 = time.perf_counter()
    iso = make_iforest().fit(Xtr)                 # unsupervised: labels never used
    fit_s = time.perf_counter() - t0
    sup = joblib.load(PIPELINE_FILE)
    thr = json.loads(METADATA_FILE.read_text())["decision_threshold"]

    a_va, a_te = anomaly_score(iso, Xva), anomaly_score(iso, Xte)
    p_va, p_te = sup.predict_proba(Xva)[:, 1], sup.predict_proba(Xte)[:, 1]

    grid = np.round(np.linspace(0, 1, 21), 2)
    val_curve = {float(w): float(average_precision_score(yva, blend(p_va, a_va, w))) for w in grid}
    w_best = max(val_curve, key=val_curve.get)

    # complementarity: of the frauds the deployed model MISSES, how many are top-1% anomalies?
    missed = (yte == 1) & (p_te < thr)
    top1 = a_te >= np.quantile(a_te, 0.99)
    res = {
        "iforest": {"n_estimators": 300, "max_samples": 4096, "fit_seconds": round(fit_s, 1),
                    "val_pr_auc": float(average_precision_score(yva, a_va)),
                    "test_pr_auc": float(average_precision_score(yte, a_te)),
                    "test_recall_in_top1pct": float(yte[top1].sum() / yte.sum()),
                    "test_precision_in_top1pct": float(yte[top1].mean())},
        "lightgbm": {"val_pr_auc": float(average_precision_score(yva, p_va)),
                     "test_pr_auc": float(average_precision_score(yte, p_te))},
        "blend": {"weight_on_lightgbm_chosen_on_val": w_best, "val_pr_auc": val_curve[w_best],
                  "test_pr_auc": float(average_precision_score(yte, blend(p_te, a_te, w_best))),
                  "val_curve": val_curve},
        "complementarity": {"frauds_missed_by_lightgbm": int(missed.sum()),
                            "of_which_in_iforest_top1pct": int((missed & top1).sum())},
    }
    (REPORT_DIR / "anomaly_results.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "blend"} | {"blend": {k: v for k, v in res["blend"].items() if k != "val_curve"}}, indent=2))

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    for s, lab, c in [(p_te, f"LightGBM (supervised)  AP={res['lightgbm']['test_pr_auc']:.3f}", "#1f4e79"),
                      (a_te, f"Isolation Forest (no labels)  AP={res['iforest']['test_pr_auc']:.3f}", "#c55a11"),
                      (blend(p_te, a_te, w_best), f"Rank blend w={w_best:.2f}  AP={res['blend']['test_pr_auc']:.3f}", "#2e8b57")]:
        p, r, _ = precision_recall_curve(yte, s)
        ax.plot(r, p, color=c, lw=1.5, label=lab)
    ax.axhline(yte.mean(), color="#8c8c8c", ls="--", lw=1)
    ax.set(xlabel="Recall", ylabel="Precision", title="Supervised vs anomaly detection (test)", ylim=(0, 1.02))
    ax.legend(fontsize=7, frameon=False, loc="upper right")
    fig.tight_layout(); fig.savefig(FIG_DIR / "anomaly_pr.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
