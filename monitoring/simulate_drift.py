"""Drift-monitoring experiment: natural and injected drift scenarios.

Usage:
    python -m monitoring.simulate_drift     # -> reports/drift_scenarios.csv, figures

Scenarios are scored against the train reference shipped in artifacts/:
  * natural: validation window, test window (later in time, unseen)
  * injected on the test window:
      amount_inflation  — Amount x1.5 (pricing / currency change)
      v14_shift         — V14 shifted by +1 train std (upstream feature-pipeline change)
      null_outage       — 20% of V1..V28 values missing (upstream outage)
Concept drift needs labels: rolling PR-AUC over 2-hour windows of the test
period is reported as the delayed-label performance monitor.
"""
from __future__ import annotations

import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from monitoring.drift import PSI_ALERT, PSI_WARN, build_reference, drift_report
from src.config import FIG_DIR, METADATA_FILE, PCA_FEATURES, PIPELINE_FILE, RAW_INPUT_FEATURES, REFERENCE_FILE, REPORT_DIR, TARGET
from src.data_pipeline import load_and_clean, temporal_split


def main() -> None:
    ref = json.loads(REFERENCE_FILE.read_text())
    thr = json.loads(METADATA_FILE.read_text())["decision_threshold"]
    model = joblib.load(PIPELINE_FILE)
    s = temporal_split(load_and_clean())
    test = s.test.copy()
    rng = np.random.default_rng(0)
    # rolling reference = previous stable window (validation period), as in production
    rolling = build_reference(s.val, model.predict_proba(s.val[RAW_INPUT_FEATURES])[:, 1])
    scen = {"test_window": test}
    a = test.copy(); a["Amount"] *= 1.5; scen["amount_inflation_x1.5"] = a
    b = test.copy(); b["V14"] += s.train["V14"].std(); scen["v14_shift_+1sd"] = b
    c = test.copy(); m = rng.random((len(c), 28)) < 0.20
    c[PCA_FEATURES] = c[PCA_FEATURES].mask(m); scen["null_outage_20pct"] = c

    rows, per = [], {}
    for name, df in scen.items():
        scores = model.predict_proba(df[RAW_INPUT_FEATURES])[:, 1]
        vs_train = drift_report(df, ref, scores)
        rep = drift_report(df, rolling, scores)
        per[name] = rep
        feats = rep[rep.feature != "__score__"]
        top = feats.sort_values("psi", ascending=False).iloc[0]
        rows.append({"scenario": name,
                     "train_ref_alerts": int((vs_train.status == "ALERT").sum()),
                     "train_ref_alerted": ",".join(vs_train.loc[vs_train.status == "ALERT", "feature"]),
                     "rolling_ref_alerts": int((rep.status == "ALERT").sum()),
                     "rolling_ref_warns": int((rep.status == "WARN").sum()),
                     "rolling_flagged": ",".join(rep.loc[rep.status != "OK", "feature"] + ":" + rep.loc[rep.status != "OK", "status"]),
                     "top_feature": top.feature, "top_psi": float(top.psi), "top_ks": float(top.ks_stat),
                     "score_psi_train_ref": float(vs_train.loc[vs_train.feature == "__score__", "psi"].iloc[0]),
                     "max_null_rate": float(feats.null_rate.max()),
                     "flag_rate_pct": float(100 * (scores >= thr).mean()),
                     "pr_auc": float(average_precision_score(df[TARGET], scores))})
    out = pd.DataFrame(rows)
    out.to_csv(REPORT_DIR / "drift_scenarios.csv", index=False)
    pd.concat({k: v for k, v in per.items()}, names=["scenario"]).to_csv(REPORT_DIR / "drift_feature_detail.csv")
    print(out.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # rolling delayed-label performance (concept drift monitor)
    test["score"] = model.predict_proba(test[RAW_INPUT_FEATURES])[:, 1]
    test["win"] = (test["Time"] // 7200).astype(int)
    roll = (test.groupby("win").apply(lambda g: pd.Series({
        "start_h": g.Time.min() / 3600, "rows": len(g), "frauds": int(g[TARGET].sum()),
        "pr_auc": average_precision_score(g[TARGET], g.score) if g[TARGET].sum() >= 3 else np.nan,
        "flag_rate_pct": 100 * (g.score >= thr).mean()}), include_groups=False).reset_index(drop=True))
    roll.to_csv(REPORT_DIR / "rolling_performance.csv", index=False)
    print(roll.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # figure: PSI of the 8 most-drifted features per injected scenario
    per["test_window vs TRAIN ref"] = drift_report(test, ref)
    fig, axes = plt.subplots(1, 4, figsize=(8.4, 2.5))
    plt.rcParams.update({"font.size": 8})
    for ax, name in zip(axes, ["test_window vs TRAIN ref", "test_window", "amount_inflation_x1.5", "v14_shift_+1sd"]):
        r = per[name][per[name].feature != "__score__"].sort_values("psi", ascending=False).head(6)[::-1]
        cols = ["#c00000" if p >= PSI_ALERT else "#ed7d31" if p >= PSI_WARN else "#2e75b6" for p in r.psi]
        ax.barh(r.feature, r.psi, color=cols)
        ax.axvline(PSI_WARN, color="#ed7d31", ls=":", lw=0.9); ax.axvline(PSI_ALERT, color="#c00000", ls="--", lw=0.9)
        ax.set_title(name if "TRAIN" in name else name + " vs rolling", fontsize=7.5); ax.tick_params(labelsize=7)
        ax.spines[["top", "right"]].set_visible(False)
    fig.supxlabel("PSI  (dotted 0.10 = warn, dashed 0.25 = alert)", fontsize=7.5)
    fig.tight_layout(); fig.savefig(FIG_DIR / "drift_psi.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
