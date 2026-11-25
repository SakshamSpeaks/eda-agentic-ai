# =============================================================
# Phase 4 - Steps 6 and 7: Evaluation + Feature Importance
# =============================================================
# Reuses models/predictions saved by 05c_train_final.py.
# No retraining happens here.
#
# Step 6: PR curves, top-k hit-rate curves, F1 (no threshold
#         tuned on test data), comparison vs baselines.
# Step 7: XGBoost gain importance + SHAP.
# =============================================================
import pandas as pd
import numpy as np
import os, warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import xgboost as xgb
import shap
from sklearn.metrics import precision_recall_curve

DATA_DIR    = "/home/ysaksham/eda_agentic_ai/eco_ml/data"
OUT_DIR     = "/home/ysaksham/eda_agentic_ai/eco_ml/outputs"
RESULTS_DIR = os.path.join(OUT_DIR, "results")
MODELS_DIR  = os.path.join(OUT_DIR, "models")
PLOTS_DIR   = os.path.join(OUT_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

EXPS   = {"A": ("ibex", "gcd"), "B": ("gcd", "ibex")}
LABELS = ["y_help", "y_strong"]
MODELS = {"xgboost": "p_xgb",
          "logreg": "p_logreg",
          "worst_slack_heuristic": "s_heuristic"}
COLORS = {"xgboost": "tab:red", "logreg": "tab:blue",
          "worst_slack_heuristic": "tab:green"}

# -------------------------------------------------------------
# Helper: per-run top-k selection (how an ECO tool would use it)
# -------------------------------------------------------------
def topk_stats(run_ids, y, s, frac):
    tmp = pd.DataFrame({"r": run_ids, "y": y, "s": s})
    hits = picked = 0
    for _, g in tmp.groupby("r"):
        k = max(1, int(np.ceil(frac * len(g))))
        hits += g.nlargest(k, "s")["y"].sum()
        picked += k
    total_pos = y.sum()
    prec = hits / picked
    rec = hits / total_pos if total_pos > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return prec, rec, f1

# =============================================================
# STEP 6: EVALUATION
# =============================================================
print("=" * 60)
print("STEP 6: EVALUATION")
print("=" * 60)

rows = []
preds = {}
for exp in EXPS:
    for label in LABELS:
        p = pd.read_csv(os.path.join(RESULTS_DIR, f"final_preds_exp{exp}_{label}.csv"))
        preds[(exp, label)] = p
        y = p["y_true"].values
        base = y.mean()
        for frac in [0.05, 0.10, 0.20]:
            for name, col in MODELS.items():
                prec, rec, f1 = topk_stats(p["run_id"].values, y, p[col].values, frac)
                rows.append({"exp": exp, "label": label, "model": name,
                             "select_top": f"{int(frac*100)}%",
                             "precision": round(prec, 4), "recall": round(rec, 4),
                             "f1": round(f1, 4), "hit_lift": round(prec / base, 2)})
            # random selection reference
            rows.append({"exp": exp, "label": label, "model": "random",
                         "select_top": f"{int(frac*100)}%",
                         "precision": round(base, 4), "recall": round(frac, 4),
                         "f1": round(2 * base * frac / (base + frac), 4),
                         "hit_lift": 1.0})

metrics = pd.DataFrame(rows)
metrics.to_csv(os.path.join(RESULTS_DIR, "06_topk_metrics.csv"), index=False)
print("\nTop-k selection metrics (per-run selection, no tuned threshold):")
print(metrics.to_string(index=False))

# Oracle best-F1 (threshold chosen ON the test set => optimistic upper bound)
print("\nOracle best-F1 over all thresholds (OPTIMISTIC, for reference only):")
for (exp, label), p in preds.items():
    for name, col in MODELS.items():
        pr, rc, _ = precision_recall_curve(p["y_true"], p[col])
        f1 = 2 * pr * rc / np.clip(pr + rc, 1e-12, None)
        print(f"  Exp {exp} {label:<9} {name:<22} best F1 = {f1.max():.4f}")

# --- Plot 1: PR curves ---
fig, axes = plt.subplots(2, 2, figsize=(13, 10))
for i, exp in enumerate(EXPS):
    for j, label in enumerate(LABELS):
        ax = axes[i, j]
        p = preds[(exp, label)]
        for name, col in MODELS.items():
            pr, rc, _ = precision_recall_curve(p["y_true"], p[col])
            ax.plot(rc, pr, label=name, color=COLORS[name], lw=1.6)
        ax.axhline(p["y_true"].mean(), color="gray", ls="--", label="random")
        ax.set_title(f"Exp {exp}: train={EXPS[exp][0]}, test={EXPS[exp][1]} | {label}")
        ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
        ax.set_ylim(0, 1); ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "06_pr_curves.png"), dpi=150)
plt.close()

# --- Plot 2: top-k hit-rate curves ---
fracs = np.linspace(0.02, 0.5, 25)
fig, axes = plt.subplots(2, 2, figsize=(13, 10))
for i, exp in enumerate(EXPS):
    for j, label in enumerate(LABELS):
        ax = axes[i, j]
        p = preds[(exp, label)]
        for name, col in MODELS.items():
            precs = [topk_stats(p["run_id"].values, p["y_true"].values,
                                p[col].values, f)[0] for f in fracs]
            ax.plot(fracs * 100, precs, label=name, color=COLORS[name], lw=1.6)
        ax.axhline(p["y_true"].mean(), color="gray", ls="--", label="random")
        ax.set_title(f"Exp {exp} | {label}: precision of top-k% candidates")
        ax.set_xlabel("% of candidates tried (per run)")
        ax.set_ylabel("Hit rate (precision)")
        ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "06_topk_curves.png"), dpi=150)
plt.close()
print(f"\nSaved plots: 06_pr_curves.png, 06_topk_curves.png in {PLOTS_DIR}")

# =============================================================
# STEP 7: FEATURE IMPORTANCE + SHAP
# =============================================================
print("\n" + "=" * 60)
print("STEP 7: FEATURE IMPORTANCE AND SHAP")
print("=" * 60)

df = pd.read_csv(os.path.join(DATA_DIR, "eco_labeled.csv"))
with open(os.path.join(DATA_DIR, "feature_cols.txt")) as f:
    all_feats = [l.strip() for l in f if l.strip()]
RUN_LEVEL = ["clk_period", "before_wns", "before_tns", "before_violations",
             "tns_per_violation", "wns_to_clk", "slack_normalized", "slack_to_clk"]
FEATS = [c for c in all_feats if c not in RUN_LEVEL]   # same as 05c

def group_name(f):
    if f.startswith("cell_type_"):   return "cell_type (all)"
    if f.startswith("action_type_"): return "action_type (all)"
    return f

imp_store = {}
for exp, (tr_name, te_name) in EXPS.items():
    te = df[df["design"] == te_name].reset_index(drop=True)
    X_te = te[FEATS].values
    for label in LABELS:
        m = xgb.XGBClassifier()
        m.load_model(os.path.join(MODELS_DIR, f"xgb_final_exp{exp}_{label}.json"))

        # Built-in gain importance (keys are f0, f1, ... because we trained on arrays)
        gain_raw = m.get_booster().get_score(importance_type="gain")
        gain = pd.Series({FEATS[int(k[1:])]: v for k, v in gain_raw.items()})
        gain = gain.reindex(FEATS).fillna(0.0)

        m# SHAP on the TEST design, computed natively by XGBoost (TreeSHAP).
        # Avoids the shap-library / xgboost version clash on base_score.
        # Output: (n_rows, n_features + 1); the last column is the bias term.
        contrib = m.get_booster().predict(xgb.DMatrix(X_te), pred_contribs=True)
        sv = contrib[:, :-1]
        mean_abs = pd.Series(np.abs(sv).mean(axis=0), index=FEATS)

        imp = pd.DataFrame({"gain": gain, "mean_abs_shap": mean_abs})
        imp["gain_rank"] = imp["gain"].rank(ascending=False)
        imp["shap_rank"] = imp["mean_abs_shap"].rank(ascending=False)
        imp = imp.sort_values("mean_abs_shap", ascending=False)
        imp.to_csv(os.path.join(RESULTS_DIR, f"07_importance_exp{exp}_{label}.csv"))
        imp_store[(exp, label)] = imp

        print(f"\n--- Exp {exp} (test={te_name}) | {label} ---")
        print("Top 10 features by mean |SHAP|:")
        print(imp.head(10)[["mean_abs_shap", "gain"]].round(5).to_string())

        grouped = mean_abs.groupby(group_name).sum().sort_values(ascending=False)
        print("Importance grouped (one-hot columns summed):")
        print(grouped.head(8).round(5).to_string())

        plt.figure()
        shap.summary_plot(sv, X_te, feature_names=FEATS, max_display=15, show=False)
        plt.title(f"SHAP: Exp {exp} (test={te_name}) | {label}")
        plt.tight_layout()
        plt.savefig(os.path.join(PLOTS_DIR, f"07_shap_exp{exp}_{label}.png"), dpi=150)
        plt.close()

# Are the two experiments learning the same thing? (stability check)
print("\n" + "=" * 60)
print("STABILITY: do Exp A and Exp B agree on feature importance?")
print("=" * 60)
for label in LABELS:
    a = imp_store[("A", label)]["mean_abs_shap"]
    b = imp_store[("B", label)]["mean_abs_shap"].reindex(a.index)
    rho = a.corr(b, method="spearman")
    print(f"  {label}: Spearman rank correlation of |SHAP| (A vs B) = {rho:.3f}")

print("\nSaved SHAP plots: 07_shap_exp*_*.png")
print("Steps 6 and 7 COMPLETE. Paste the output (not the plots).")
