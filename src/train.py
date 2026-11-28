"""Model fitting, imbalance ablation, threshold tuning and artifact export.

Usage:
    python -m src.train

Protocol (test window is never touched here):
  1. fit every candidate on TRAIN only (preprocessing included, via Pipeline)
  2. select model / imbalance weight by PR-AUC on VALIDATION
  3. choose the decision threshold that minimises expected business cost on VALIDATION
  4. serialize the fitted pipeline + fallback model + metadata + drift reference
"""
from __future__ import annotations

import hashlib
import json
import logging
import platform
import time
from datetime import datetime, timezone

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    ARTIFACT_DIR, DATA_SHA256, FALLBACK_FILE, FN_FIXED_COST, FP_COST, METADATA_FILE,
    MODEL_FEATURES, PIPELINE_FILE, RANDOM_STATE, RAW_INPUT_FEATURES, REFERENCE_FILE,
    REPORT_DIR, TARGET,
)
from src.data_pipeline import fetch_data, leakage_audit, load_and_clean, temporal_split
from src.features import FraudFeatureBuilder
from monitoring.drift import build_reference

log = logging.getLogger("train")


# --------------------------------------------------------------------------- builders
def make_logreg() -> Pipeline:
    """Interpretable baseline: scaled linear model with class-balanced loss."""
    return Pipeline([
        ("features", FraudFeatureBuilder()),
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(class_weight="balanced", max_iter=2000, C=0.1,
                                   random_state=RANDOM_STATE)),
    ])


def make_lgbm(scale_pos_weight: float, num_leaves: int, min_child_samples: int) -> Pipeline:
    return Pipeline([
        ("features", FraudFeatureBuilder()),
        ("impute", SimpleImputer(strategy="median")),
        ("clf", lgb.LGBMClassifier(
            n_estimators=400, learning_rate=0.03, num_leaves=num_leaves,
            min_child_samples=min_child_samples, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.8, reg_lambda=1.0, scale_pos_weight=scale_pos_weight,
            random_state=RANDOM_STATE, n_jobs=4, verbose=-1,
        )),
    ])


# --------------------------------------------------------------------------- cost
def expected_cost(y: np.ndarray, score: np.ndarray, amount: np.ndarray, thr: float) -> float:
    """EUR cost of a decision policy 'flag if score >= thr'."""
    flag = score >= thr
    fn = (y == 1) & ~flag
    fp = (y == 0) & flag
    return float((amount[fn] + FN_FIXED_COST).sum() + FP_COST * fp.sum())


def tune_threshold(y, score, amount, grid=None) -> tuple[float, pd.DataFrame]:
    grid = np.unique(np.concatenate([np.linspace(0.01, 0.99, 99), np.quantile(score, 1 - np.logspace(-4, -1.3, 60))])) if grid is None else grid
    rows = []
    for t in grid:
        flag = score >= t
        tp = int(((y == 1) & flag).sum()); fp = int(((y == 0) & flag).sum())
        fn = int(((y == 1) & ~flag).sum())
        rows.append({"threshold": float(t), "cost_eur": expected_cost(y, score, amount, t),
                     "tp": tp, "fp": fp, "fn": fn,
                     "precision": tp / (tp + fp) if tp + fp else np.nan,
                     "recall": tp / (tp + fn) if tp + fn else np.nan})
    curve = pd.DataFrame(rows).sort_values("threshold")
    best = curve.loc[curve["cost_eur"].idxmin()]
    return float(best["threshold"]), curve


# --------------------------------------------------------------------------- heuristic
def fit_heuristic(X_train: pd.DataFrame, X_val: pd.DataFrame, y_val: np.ndarray,
                  feature: str = "V14") -> dict:
    """Interpretable one-feature rule 'flag if V14 <= cut' (V14 is the top-gain feature).

    Candidate cuts are quantiles of the TRAINING distribution; the cut minimising
    expected cost on VALIDATION is kept. Used twice: as an interpretable baseline
    and as the last-resort scorer in the serving fallback chain (it needs no model file).
    """
    grid = np.quantile(X_train[feature], np.linspace(0.0005, 0.05, 60))
    amt, x = X_val["Amount"].to_numpy(), X_val[feature].to_numpy()
    costs = [expected_cost(y_val, -x, amt, -c) for c in grid]
    cut = float(grid[int(np.argmin(costs))])
    flag = x <= cut
    return {"feature": feature, "cut": cut,
            # reported 'probabilities' = empirical fraud rates on VALIDATION
            "p_flagged": float(y_val[flag].mean()) if flag.any() else 0.5,
            "p_unflagged": float(y_val[~flag].mean()),
            "val_cost_eur": float(min(costs)),
            "val_pr_auc": float(average_precision_score(y_val, -x))}


# --------------------------------------------------------------------------- main
def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    fetch_data()
    split = temporal_split(load_and_clean())
    Xtr, ytr = split.xy("train"); Xva, yva = split.xy("val")
    neg_pos = float((ytr == 0).sum() / (ytr == 1).sum())
    log.info("train neg/pos ratio = %.1f", neg_pos)

    candidates: dict[str, Pipeline] = {
        "dummy_prior": Pipeline([("features", FraudFeatureBuilder()),
                                 ("clf", DummyClassifier(strategy="prior"))]),
        "logreg_balanced": make_logreg(),
    }
    # imbalance ablation: unweighted vs sqrt-ratio vs full-ratio loss weighting
    for spw_name, spw in {"w1": 1.0, "wsqrt": float(np.sqrt(neg_pos)), "wfull": neg_pos}.items():
        for nl, mcs in [(15, 50), (31, 100)]:
            candidates[f"lgbm_{spw_name}_nl{nl}"] = make_lgbm(spw, nl, mcs)

    results, fitted = [], {}
    for name, pipe in candidates.items():
        t0 = time.perf_counter()
        pipe.fit(Xtr, ytr)
        fit_s = time.perf_counter() - t0
        p = pipe.predict_proba(Xva)[:, 1]
        res = {"model": name, "val_pr_auc": average_precision_score(yva, p),
               "val_roc_auc": roc_auc_score(yva, p), "fit_seconds": round(fit_s, 2)}
        if name.startswith("lgbm"):
            res["scale_pos_weight"] = round(pipe.named_steps["clf"].scale_pos_weight, 2)
        results.append(res); fitted[name] = pipe
        log.info("%-22s val PR-AUC=%.4f ROC-AUC=%.4f (%.1fs)", name, res["val_pr_auc"], res["val_roc_auc"], fit_s)

    res_df = pd.DataFrame(results).sort_values("val_pr_auc", ascending=False)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    res_df.to_csv(REPORT_DIR / "model_selection.csv", index=False)

    lgbm_rows = res_df[res_df.model.str.startswith("lgbm")]
    best_name = lgbm_rows.iloc[0]["model"]
    best = fitted[best_name]
    log.info("selected %s", best_name)

    # threshold tuning on validation (for both the main model and the fallback)
    amt_va = Xva["Amount"].to_numpy(); y_va = yva.to_numpy()
    p_best = best.predict_proba(Xva)[:, 1]
    thr, curve = tune_threshold(y_va, p_best, amt_va)
    curve.to_csv(REPORT_DIR / "val_cost_curve.csv", index=False)
    fb = fitted["logreg_balanced"]
    thr_fb, _ = tune_threshold(y_va, fb.predict_proba(Xva)[:, 1], amt_va)
    log.info("cost-optimal threshold: model=%.4f fallback=%.4f", thr, thr_fb)
    heuristic = fit_heuristic(Xtr, Xva, y_va)
    log.info("heuristic rule: flag if %s <= %.4f (val cost %.0f EUR)", heuristic["feature"],
             heuristic["cut"], heuristic["val_cost_eur"])

    # ------------------------------------------------------------- serialize
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best, PIPELINE_FILE, compress=3)
    joblib.dump(fb, FALLBACK_FILE, compress=3)
    ref = build_reference(Xtr, best.predict_proba(Xtr)[:, 1])
    REFERENCE_FILE.write_text(json.dumps(ref))

    # Content-addressed version: identical model bytes -> identical version label,
    # so a deterministic re-train never looks like a new model in logs/monitoring.
    artifact_sha = hashlib.sha256(PIPELINE_FILE.read_bytes()).hexdigest()
    clf = best.named_steps["clf"]
    importance = dict(sorted(zip(MODEL_FEATURES, clf.booster_.feature_importance("gain").round(1).tolist()),
                             key=lambda kv: -kv[1]))
    meta = {
        "model_name": "fraud-lgbm",
        "model_version": f"{best_name}-{artifact_sha[:10]}",
        "artifact_sha256": artifact_sha,
        "selected_candidate": best_name,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "input_features": RAW_INPUT_FEATURES,
        "model_features": MODEL_FEATURES,
        "decision_threshold": thr,
        "fallback_threshold": thr_fb,
        "heuristic_rule": heuristic,
        "cost_model": {"fn_cost": "Amount + %.0f EUR" % FN_FIXED_COST, "fp_cost_eur": FP_COST},
        "hyperparameters": {k: v for k, v in clf.get_params().items()
                            if k in ("n_estimators", "learning_rate", "num_leaves", "min_child_samples",
                                     "subsample", "colsample_bytree", "reg_lambda", "scale_pos_weight")},
        "validation": {"pr_auc": float(average_precision_score(y_va, p_best)),
                       "roc_auc": float(roc_auc_score(y_va, p_best)),
                       "min_cost_eur": float(curve.cost_eur.min())},
        "data": {"sha256": DATA_SHA256, "split_cutoffs_seconds": split.cutoffs,
                 "audit": leakage_audit(split)},
        "feature_importance_gain": importance,
        "env": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                "lightgbm": lgb.__version__, "numpy": np.__version__, "pandas": pd.__version__},
    }
    METADATA_FILE.write_text(json.dumps(meta, indent=2))
    log.info("artifacts written to %s", ARTIFACT_DIR)
    print(res_df.to_string(index=False))


if __name__ == "__main__":
    main()
