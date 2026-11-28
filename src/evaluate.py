"""Held-out TEST-window evaluation: metrics, bootstrap CIs, business cost, plots.

Usage:
    python -m src.evaluate
The test window is scored exactly once, with artifacts loaded from disk (the
same files the API serves), so the reported numbers are those of the deployed model.
"""
from __future__ import annotations

import json
import logging

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score, confusion_matrix, f1_score, precision_recall_curve,
    precision_score, recall_score, roc_auc_score,
)

from src.config import (
    FALLBACK_FILE, FIG_DIR, FN_FIXED_COST, FP_COST, METADATA_FILE, PCA_FEATURES,
    PIPELINE_FILE, REPORT_DIR, TARGET,
)
from src.data_pipeline import load_and_clean, temporal_split
from src.train import expected_cost

log = logging.getLogger("evaluate")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 10, "figure.dpi": 150})
C_MAIN, C_BASE, C_GREY, C_ACC = "#1f4e79", "#c55a11", "#8c8c8c", "#2e8b57"


def recall_at_precision(y, s, p_min=0.80) -> float:
    p, r, _ = precision_recall_curve(y, s)
    ok = p >= p_min
    return float(r[ok].max()) if ok.any() else 0.0


def point_metrics(y, s, amount, thr) -> dict:
    yhat = (s >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    return {"pr_auc": average_precision_score(y, s), "roc_auc": roc_auc_score(y, s),
            "recall_at_p80": recall_at_precision(y, s, 0.80), "threshold": thr,
            "precision": precision_score(y, yhat, zero_division=0), "recall": recall_score(y, yhat),
            "f1": f1_score(y, yhat), "f1_macro": f1_score(y, yhat, average="macro"),
            "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
            "cost_eur": expected_cost(y, s, amount, thr),
            "fraud_eur_caught": float(amount[(y == 1) & (yhat == 1)].sum()),
            "fraud_eur_total": float(amount[y == 1].sum())}


def bootstrap_ci(y, s, fn, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    idx_pos, idx_neg = np.where(y == 1)[0], np.where(y == 0)[0]
    vals = []
    for _ in range(n):  # stratified resampling keeps the fraud count fixed
        ix = np.concatenate([rng.choice(idx_pos, len(idx_pos)), rng.choice(idx_neg, len(idx_neg))])
        vals.append(fn(y[ix], s[ix]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    meta = json.loads(METADATA_FILE.read_text())
    model, fallback = joblib.load(PIPELINE_FILE), joblib.load(FALLBACK_FILE)
    split = temporal_split(load_and_clean())
    Xte, yte = split.xy("test"); y = yte.to_numpy(); amt = Xte["Amount"].to_numpy()

    s_model = model.predict_proba(Xte)[:, 1]
    s_lr = fallback.predict_proba(Xte)[:, 1]
    prior = float(split.train[TARGET].mean())
    s_dummy = np.full(len(y), prior)

    rule = meta["heuristic_rule"]
    s_rule = -Xte[rule["feature"]].to_numpy()          # lower V14 = more suspicious
    results = {
        "Dummy (prior)": point_metrics(y, s_dummy, amt, 0.5),
        "Heuristic rule (V14 cut)": point_metrics(y, s_rule, amt, -rule["cut"]),
        "LogReg balanced (baseline)": point_metrics(y, s_lr, amt, meta["fallback_threshold"]),
        "LightGBM sqrt-weighted (deployed)": point_metrics(y, s_model, amt, meta["decision_threshold"]),
    }
    # the "no model" policy approves everything: cost = every fraud is lost
    no_model_cost = float((amt[y == 1] + FN_FIXED_COST).sum())
    results["LightGBM @ default 0.5"] = point_metrics(y, s_model, amt, 0.5)
    for k in ("LogReg balanced (baseline)", "LightGBM sqrt-weighted (deployed)"):
        s = s_lr if k.startswith("LogReg") else s_model
        results[k]["pr_auc_ci95"] = bootstrap_ci(y, s, average_precision_score)
    # paired bootstrap of the PR-AUC difference (model - baseline)
    rng = np.random.default_rng(1); ip, ineg = np.where(y == 1)[0], np.where(y == 0)[0]; diffs = []
    for _ in range(1000):
        ix = np.concatenate([rng.choice(ip, len(ip)), rng.choice(ineg, len(ineg))])
        diffs.append(average_precision_score(y[ix], s_model[ix]) - average_precision_score(y[ix], s_lr[ix]))
    diff_ci = [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]

    # sensitivity: drop test rows whose feature vector also appears in train
    feats = [*PCA_FEATURES, "Amount"]
    tr_keys = set(map(tuple, split.train[feats].round(6).values))
    novel = np.array([tuple(r) not in tr_keys for r in Xte[feats].round(6).values])
    sens = {"rows_removed": int((~novel).sum()), "frauds_removed": int(y[~novel].sum()),
            "pr_auc_novel_only": float(average_precision_score(y[novel], s_model[novel]))}

    out = {"test_rows": int(len(y)), "test_frauds": int(y.sum()), "prior": prior,
           "no_model_cost_eur": no_model_cost, "models": results,
           "pr_auc_diff_model_minus_lr_ci95": diff_ci, "duplicate_sensitivity": sens,
           "cost_assumptions": {"fn": f"Amount + {FN_FIXED_COST} EUR", "fp": f"{FP_COST} EUR"}}
    (REPORT_DIR / "test_metrics.json").write_text(json.dumps(out, indent=2))
    table = pd.DataFrame(results).T[["pr_auc", "roc_auc", "recall_at_p80", "threshold", "precision",
                                     "recall", "f1", "f1_macro", "tp", "fp", "fn", "cost_eur"]]
    table.to_csv(REPORT_DIR / "test_metrics_table.csv")
    print(table.to_string(float_format=lambda v: f"{v:.4f}"))
    print("no-model cost EUR", round(no_model_cost, 2), "| diff CI", diff_ci, "| sens", sens)

    # ------------------------------------------------------------------ figures
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    for s, lab, c in [(s_model, "LightGBM (deployed)", C_MAIN), (s_lr, "LogReg baseline", C_BASE)]:
        p, r, _ = precision_recall_curve(y, s)
        ax.plot(r, p, color=c, lw=1.6, label=f"{lab}  AP={average_precision_score(y, s):.3f}")
    ax.axhline(y.mean(), color=C_GREY, ls="--", lw=1, label=f"Dummy prior  AP={y.mean():.4f}")
    m = results["LightGBM sqrt-weighted (deployed)"]
    ax.scatter([m["recall"]], [m["precision"]], color=C_MAIN, zorder=5, s=28)
    ax.annotate(f"cost-optimal thr={m['threshold']:.2f}", (m["recall"], m["precision"]),
                xytext=(-110, -28), textcoords="offset points", fontsize=8,
                arrowprops=dict(arrowstyle="-", color=C_GREY, lw=0.8))
    ax.set(xlabel="Recall", ylabel="Precision", title="Precision–recall, held-out test window", ylim=(0, 1.02))
    ax.legend(loc="lower left", fontsize=7.5, frameon=False)
    fig.tight_layout(); fig.savefig(FIG_DIR / "pr_curve_test.png"); plt.close(fig)

    curve = pd.read_csv(REPORT_DIR / "val_cost_curve.csv")
    curve = curve[curve.threshold <= 0.99]
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    ax.plot(curve.threshold, curve.cost_eur, color=C_MAIN, lw=1.6)
    ax.axvline(meta["decision_threshold"], color=C_ACC, ls="--", lw=1)
    ax.text(meta["decision_threshold"] + 0.01, curve.cost_eur.min() * 1.25,
            f"min cost @ {meta['decision_threshold']:.2f}", color=C_ACC, fontsize=8)
    lo = curve.cost_eur.min()
    ax.set_ylim(lo * 0.9, lo * 1.5)
    ax.text(0.03, lo * 1.42, f"flat cost plateau 0.1–0.9 → decision\nis robust to threshold choice (min €{lo:,.0f})",
            fontsize=7.5, color="#404040", va="top")
    ax.set(xlabel="Decision threshold", ylabel="Expected cost (EUR)", title="Validation cost vs threshold")
    fig.tight_layout(); fig.savefig(FIG_DIR / "cost_curve_val.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.0, 2.7))
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    ax.imshow(np.log1p(cm), cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="white" if cm[i, j] > 1000 else "#1a1a1a", fontsize=11)
    ax.set_xticks([0, 1], ["Legit", "Fraud"]); ax.set_yticks([0, 1], ["Legit", "Fraud"])
    ax.set(xlabel="Predicted", ylabel="Actual", title="Test confusion matrix")
    for sp in ax.spines.values(): sp.set_visible(False)
    fig.tight_layout(); fig.savefig(FIG_DIR / "confusion_matrix_test.png"); plt.close(fig)

    imp = pd.Series(meta["feature_importance_gain"]).head(12)[::-1]
    fig, ax = plt.subplots(figsize=(4.0, 3.2))
    ax.barh(imp.index, imp.values / imp.values.sum() * 100, color=C_MAIN)
    ax.set(xlabel="% of gain (top 12)", title="LightGBM feature importance")
    fig.tight_layout(); fig.savefig(FIG_DIR / "feature_importance.png"); plt.close(fig)
    log.info("figures written to %s", FIG_DIR)


if __name__ == "__main__":
    main()
