# =============================================================
# Phase 4 - Step 5b: Diagnose weak cross-design results
# =============================================================
# Tests three feature sets with FIXED, modest XGBoost params
# (no Optuna) so differences come from features, not tuning.
#   F0: original 52 features
#   F1: drop run-level / scale-dependent features
#   F2: F1 + within-run relative (rank / z-score) features
# =============================================================

import pandas as pd
import numpy as np
import os
import warnings
warnings.filterwarnings("ignore")

import xgboost as xgb
from sklearn.metrics import average_precision_score

DATA_DIR    = "/home/ysaksham/eda_agentic_ai/eco_ml/data"
RAW_PATH    = "/home/ysaksham/eda_agentic_ai/eco_ml/data/eco_dataset_all.csv"
RESULTS_DIR = "/home/ysaksham/eda_agentic_ai/eco_ml/outputs/results"
os.makedirs(RESULTS_DIR, exist_ok=True)

SEEDS = [0, 1, 2]
TOP_FRAC = 0.10

# -------------------------------------------------------------
# Load labeled data and attach gate id from the raw file
# -------------------------------------------------------------
df  = pd.read_csv(os.path.join(DATA_DIR, "eco_labeled.csv"))
raw = pd.read_csv(RAW_PATH, usecols=["design", "run_id", "action_cell"])

assert len(df) == len(raw)
assert (df["design"].values == raw["design"].values).all()
assert (df["run_id"].values == raw["run_id"].values).all()
df["action_cell"] = raw["action_cell"].values

with open(os.path.join(DATA_DIR, "feature_cols.txt")) as f:
    feature_cols = [l.strip() for l in f if l.strip()]

# =============================================================
# 1. GATE OVERLAP ACROSS RUNS (explains the fake CV scores)
# =============================================================
print("=" * 60)
print("1. SAME GATE APPEARING IN MULTIPLE RUNS")
print("=" * 60)
for d in ["gcd", "ibex"]:
    sub = df[df["design"] == d]
    runs_per_gate = sub.groupby("action_cell")["run_id"].nunique()
    multi = runs_per_gate[runs_per_gate > 1].index
    frac = sub["action_cell"].isin(multi).mean()
    print(f"  {d:<5} rows={len(sub):,}  unique gates={sub['action_cell'].nunique():,}  "
          f"rows whose gate appears in >1 run: {frac*100:.1f}%")

# =============================================================
# 2. WITHIN-RUN RELATIVE FEATURES (scale-free)
# Uses only pre-ECO info from the candidate set of the same run
# =============================================================
g = df.groupby("run_id")
df["slack_rank_pct"]  = g["cell_slack"].rank(pct=True)
df["fanout_rank_pct"] = g["fanout"].rank(pct=True)
df["area_rank_pct"]   = g["area_delta"].rank(pct=True)
df["slack_z"] = (df["cell_slack"] - g["cell_slack"].transform("mean")) / \
                (g["cell_slack"].transform("std") + 1e-9)
relative_cols = ["slack_rank_pct", "fanout_rank_pct", "area_rank_pct", "slack_z"]

run_level = ["clk_period", "before_wns", "before_tns", "before_violations",
             "tns_per_violation", "wns_to_clk", "slack_normalized", "slack_to_clk"]

F0 = feature_cols
F1 = [c for c in feature_cols if c not in run_level]
F2 = F1 + relative_cols
FEATURE_SETS = {"F0_original": F0, "F1_no_runlevel": F1, "F2_plus_relative": F2}
print(f"\nFeature counts: F0={len(F0)}  F1={len(F1)}  F2={len(F2)}")

# =============================================================
# 3. METRICS
# =============================================================
def topk_precision(test_df, label, proba, frac=TOP_FRAC):
    """Within EACH run pick top frac of candidates, pool hits."""
    tmp = pd.DataFrame({"run_id": test_df["run_id"].values,
                        "y": test_df[label].values, "p": proba})
    hits = picked = 0
    for _, s in tmp.groupby("run_id"):
        k = max(1, int(np.ceil(frac * len(s))))
        hits += s.nlargest(k, "p")["y"].sum()
        picked += k
    return hits / picked

PARAMS = dict(max_depth=4, n_estimators=200, learning_rate=0.05,
              subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
              eval_metric="aucpr", n_jobs=-1, verbosity=0)

experiments = {"A": ("ibex", "gcd"), "B": ("gcd", "ibex")}
rows = []

for exp, (tr_name, te_name) in experiments.items():
    tr = df[df["design"] == tr_name]
    te = df[df["design"] == te_name]
    for label in ["y_help", "y_strong"]:
        base = te[label].mean()
        spw = (len(tr) - tr[label].sum()) / tr[label].sum()
        for fs_name, cols in FEATURE_SETS.items():
            pr, p10 = [], []
            for seed in SEEDS:
                m = xgb.XGBClassifier(**PARAMS, scale_pos_weight=spw,
                                      random_state=seed)
                m.fit(tr[cols].values, tr[label].values)
                proba = m.predict_proba(te[cols].values)[:, 1]
                pr.append(average_precision_score(te[label].values, proba))
                p10.append(topk_precision(te, label, proba))
            rows.append({
                "exp": exp, "label": label, "features": fs_name,
                "base_rate": round(base, 4),
                "pr_auc": round(np.mean(pr), 4),
                "pr_lift": round(np.mean(pr) / base, 2),
                "prec@top10%": round(np.mean(p10), 4),
                "top10_lift": round(np.mean(p10) / base, 2),
            })

res = pd.DataFrame(rows)
print("\n" + "=" * 60)
print("2. FEATURE-SET COMPARISON (mean of 3 seeds, test design)")
print("=" * 60)
print(res.to_string(index=False))
res.to_csv(os.path.join(RESULTS_DIR, "05b_diagnosis.csv"), index=False)

print("\nLift of 1.0 = random. Higher is better.")
print("Step 5b COMPLETE. Paste the output.")
