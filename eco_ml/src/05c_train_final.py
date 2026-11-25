# =============================================================
# Phase 4 - Step 5c: Final training with leakage-free CV
# =============================================================
import pandas as pd
import numpy as np
import os, json, warnings
warnings.filterwarnings("ignore")

import xgboost as xgb
import optuna
from sklearn.linear_model    import LogisticRegression
from sklearn.preprocessing   import StandardScaler
from sklearn.pipeline        import Pipeline
from sklearn.model_selection import GroupKFold
from sklearn.metrics         import average_precision_score
optuna.logging.set_verbosity(optuna.logging.WARNING)

DATA_DIR    = "/home/ysaksham/eda_agentic_ai/eco_ml/data"
RAW_PATH    = os.path.join(DATA_DIR, "eco_dataset_all.csv")
OUT_DIR     = "/home/ysaksham/eda_agentic_ai/eco_ml/outputs"
MODELS_DIR  = os.path.join(OUT_DIR, "models")
RESULTS_DIR = os.path.join(OUT_DIR, "results")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

SEED, N_TRIALS, N_SPLITS, N_BOOT, TOP_FRAC = 42, 40, 5, 200, 0.10

# -------------------------------------------------------------
# Load data, attach gate id (action_cell) from the raw file
# -------------------------------------------------------------
df  = pd.read_csv(os.path.join(DATA_DIR, "eco_labeled.csv"))
raw = pd.read_csv(RAW_PATH, usecols=["design", "run_id", "action_cell"])
assert len(df) == len(raw)
assert (df["design"].values == raw["design"].values).all()
assert (df["run_id"].values == raw["run_id"].values).all()
# gate identity = design + instance name (names can repeat across designs)
df["gate_id"] = df["design"] + "::" + raw["action_cell"].values

with open(os.path.join(DATA_DIR, "feature_cols.txt")) as f:
    all_feats = [l.strip() for l in f if l.strip()]

# F1: drop run-level / scale-dependent features (design fingerprints)
RUN_LEVEL = ["clk_period", "before_wns", "before_tns", "before_violations",
             "tns_per_violation", "wns_to_clk", "slack_normalized", "slack_to_clk"]
FEATS = [c for c in all_feats if c not in RUN_LEVEL]
print(f"Using {len(FEATS)} features (F1, no run-level features)")

# -------------------------------------------------------------
# Metrics
# -------------------------------------------------------------
def topk_precision(run_ids, y, score, frac=TOP_FRAC):
    tmp = pd.DataFrame({"r": run_ids, "y": y, "s": score})
    hits = picked = 0
    for _, s in tmp.groupby("r"):
        k = max(1, int(np.ceil(frac * len(s))))
        hits += s.nlargest(k, "s")["y"].sum()
        picked += k
    return hits / picked

def cluster_bootstrap_ci(groups, y, score, n_boot=N_BOOT, seed=0):
    """Resample whole gates (not rows) so correlated rows stay together."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    idx_by_g = {g: np.where(groups == g)[0] for g in uniq}
    vals = []
    for _ in range(n_boot):
        samp = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by_g[g] for g in samp])
        if y[idx].sum() == 0:
            continue
        vals.append(average_precision_score(y[idx], score[idx]))
    return np.percentile(vals, [2.5, 97.5])

def evaluate(name, exp, label, te, score):
    y = te[label].values
    base = y.mean()
    pr = average_precision_score(y, score)
    lo, hi = cluster_bootstrap_ci(te["gate_id"].values, y, score)
    p10 = topk_precision(te["run_id"].values, y, score)
    return {"exp": exp, "label": label, "model": name,
            "base_rate": round(base, 4),
            "pr_auc": round(pr, 4), "ci95": f"[{lo:.3f}, {hi:.3f}]",
            "pr_lift": round(pr / base, 2),
            "prec@top10%": round(p10, 4), "top10_lift": round(p10 / base, 2)}

# -------------------------------------------------------------
# Optuna objective: GroupKFold grouped by GATE
# -------------------------------------------------------------
def make_objective(X, y, groups, spw):
    def objective(trial):
        params = dict(
            max_depth        = trial.suggest_int("max_depth", 2, 5),
            min_child_weight = trial.suggest_int("min_child_weight", 5, 50),
            reg_lambda       = trial.suggest_float("reg_lambda", 1.0, 20.0, log=True),
            reg_alpha        = trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
            subsample        = trial.suggest_float("subsample", 0.5, 0.9),
            colsample_bytree = trial.suggest_float("colsample_bytree", 0.4, 0.9),
            learning_rate    = trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
            n_estimators     = trial.suggest_int("n_estimators", 50, 300),
            scale_pos_weight = spw, eval_metric="aucpr",
            random_state=SEED, n_jobs=-1, verbosity=0)
        scores = []
        for tr_i, va_i in GroupKFold(n_splits=N_SPLITS).split(X, y, groups):
            if y[va_i].sum() == 0:
                continue
            m = xgb.XGBClassifier(**params)
            m.fit(X[tr_i], y[tr_i])
            scores.append(average_precision_score(y[va_i], m.predict_proba(X[va_i])[:, 1]))
        return np.mean(scores) if scores else 0.0
    return objective

# -------------------------------------------------------------
# Main loop
# -------------------------------------------------------------
experiments = {"A": ("ibex", "gcd"), "B": ("gcd", "ibex")}
rows, all_params = [], {}

for exp, (tr_name, te_name) in experiments.items():
    tr = df[df["design"] == tr_name].reset_index(drop=True)
    te = df[df["design"] == te_name].reset_index(drop=True)
    X_tr, X_te = tr[FEATS].values, te[FEATS].values
    groups = tr["gate_id"].values
    print("\n" + "=" * 60)
    print(f"EXPERIMENT {exp}: train={tr_name} ({len(np.unique(groups)):,} gates), test={te_name}")
    print("=" * 60)

    for label in ["y_help", "y_strong"]:
        y_tr = tr[label].values
        spw = round((len(y_tr) - y_tr.sum()) / y_tr.sum(), 2)
        print(f"\n  Label {label}  (scale_pos_weight={spw})")

        # Baseline 1: worst-slack-first heuristic (no training)
        h_score = -te["cell_slack"].values
        rows.append(evaluate("heuristic_worst_slack", exp, label, te, h_score))

        # Baseline 2: logistic regression
        lr = Pipeline([("sc", StandardScaler()),
                       ("clf", LogisticRegression(class_weight="balanced",
                                                  max_iter=2000, random_state=SEED))])
        lr.fit(X_tr, y_tr)
        lr_score = lr.predict_proba(X_te)[:, 1]
        rows.append(evaluate("logreg", exp, label, te, lr_score))

        # XGBoost + Optuna (gate-grouped CV)
        study = optuna.create_study(direction="maximize",
                                    sampler=optuna.samplers.TPESampler(seed=SEED))
        study.optimize(make_objective(X_tr, y_tr, groups, spw), n_trials=N_TRIALS)
        print(f"    Best gate-grouped CV PR-AUC: {study.best_value:.4f}")

        final = xgb.XGBClassifier(**study.best_params, scale_pos_weight=spw,
                                  eval_metric="aucpr", random_state=SEED,
                                  n_jobs=-1, verbosity=0)
        final.fit(X_tr, y_tr)
        xgb_score = final.predict_proba(X_te)[:, 1]
        res = evaluate("xgboost_optuna", exp, label, te, xgb_score)
        res["cv_pr_auc"] = round(study.best_value, 4)
        rows.append(res)

        key = f"exp{exp}_{label}"
        final.save_model(os.path.join(MODELS_DIR, f"xgb_final_{key}.json"))
        all_params[key] = {**study.best_params, "scale_pos_weight": spw,
                           "cv_pr_auc": round(study.best_value, 4)}
        pd.DataFrame({"run_id": te["run_id"], "gate_id": te["gate_id"],
                      "y_true": te[label], "p_xgb": xgb_score,
                      "p_logreg": lr_score, "s_heuristic": h_score}
                     ).to_csv(os.path.join(RESULTS_DIR, f"final_preds_{key}.csv"), index=False)

with open(os.path.join(RESULTS_DIR, "best_params_final.json"), "w") as f:
    json.dump(all_params, f, indent=2)

out = pd.DataFrame(rows)
out.to_csv(os.path.join(RESULTS_DIR, "05c_final_results.csv"), index=False)
print("\n" + "=" * 60)
print("FINAL RESULTS (test design, lift 1.0 = random)")
print("=" * 60)
print(out.to_string(index=False))
print("\nStep 5c COMPLETE. Paste the output.")
