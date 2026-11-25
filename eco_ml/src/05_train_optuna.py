# =============================================================
# Phase 4 - Step 5: Train with Optuna Hyperparameter Search
# =============================================================
# We train XGBoost with Optuna for hyperparameter tuning.
#
# Rules we strictly follow:
# 1. Test design is NEVER touched during tuning
# 2. Optuna CV uses GroupKFold grouped by run_id
# 3. Objective metric is PR-AUC (right metric for imbalance)
# 4. Baseline model trained first (logistic regression)
# 5. Best params saved to JSON for reproducibility
# 6. We train for BOTH labels: y_help and y_strong
# 7. We run BOTH experiments: A (ibex->gcd) and B (gcd->ibex)
# =============================================================

import pandas as pd
import numpy as np
import os
import json
import warnings
warnings.filterwarnings("ignore")

from sklearn.linear_model    import LogisticRegression
from sklearn.preprocessing   import StandardScaler
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.metrics         import average_precision_score
from sklearn.pipeline        import Pipeline

import xgboost as xgb
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

# =============================================================
# CONFIG
# =============================================================
DATA_DIR    = "/home/ysaksham/eda_agentic_ai/eco_ml/data"
OUTPUT_DIR  = "/home/ysaksham/eda_agentic_ai/eco_ml/outputs"
MODELS_DIR  = os.path.join(OUTPUT_DIR, "models")
RESULTS_DIR = os.path.join(OUTPUT_DIR, "results")
os.makedirs(MODELS_DIR,  exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

RANDOM_SEED   = 42
N_TRIALS      = 50      # Optuna trials per experiment+label combo
LABELS        = ["y_help", "y_strong"]
EXPERIMENTS   = {
    "A": {"train": "train_A.csv", "test": "test_A.csv",
          "train_name": "ibex",   "test_name": "gcd"},
    "B": {"train": "train_B.csv", "test": "test_B.csv",
          "train_name": "gcd",    "test_name": "ibex"},
}

# =============================================================
# HELPER: load feature columns
# =============================================================
def load_feature_cols():
    path = os.path.join(DATA_DIR, "feature_cols.txt")
    with open(path) as f:
        return [line.strip() for line in f if line.strip()]

# =============================================================
# HELPER: compute scale_pos_weight from training labels
# =============================================================
def get_spw(y):
    pos = y.sum()
    neg = len(y) - pos
    return round(neg / pos, 2) if pos > 0 else 1.0

# =============================================================
# HELPER: GroupKFold PR-AUC cross validation
# =============================================================
def cv_pr_auc(model, X, y, groups, n_splits):
    """
    Runs GroupKFold CV and returns mean PR-AUC across folds.
    Groups ensure rows from the same run_id stay together.
    """
    gkf    = GroupKFold(n_splits=n_splits)
    scores = []
    for train_idx, val_idx in gkf.split(X, y, groups):
        X_tr, X_val = X[train_idx], X[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]

        # Skip fold if val has no positives (PR-AUC undefined)
        if y_val.sum() == 0:
            continue

        model.fit(X_tr, y_tr)
        proba  = model.predict_proba(X_val)[:, 1]
        score  = average_precision_score(y_val, proba)
        scores.append(score)

    return np.mean(scores) if scores else 0.0

# =============================================================
# BASELINE MODEL: Logistic Regression
# Simple model to compare against XGBoost
# If XGBoost does not beat this, something is wrong
# =============================================================
def train_baseline(X_train, y_train, X_test, y_test, groups,
                   n_splits, label, exp_name):
    print(f"\n  --- Baseline: Logistic Regression ---")

    spw = get_spw(y_train)

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf",    LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=RANDOM_SEED
        ))
    ])

    # CV score on training design
    gkf    = GroupKFold(n_splits=n_splits)
    scores = []
    for tr_idx, val_idx in gkf.split(X_train, y_train, groups):
        X_tr, X_val = X_train[tr_idx], X_train[val_idx]
        y_tr, y_val = y_train[tr_idx], y_train[val_idx]
        if y_val.sum() == 0:
            continue
        pipe.fit(X_tr, y_tr)
        proba = pipe.predict_proba(X_val)[:, 1]
        scores.append(average_precision_score(y_val, proba))

    cv_score = np.mean(scores) if scores else 0.0

    # Final fit on all training data
    pipe.fit(X_train, y_train)
    test_proba = pipe.predict_proba(X_test)[:, 1]
    test_score = average_precision_score(y_test, test_proba)

    print(f"    CV PR-AUC  (train design): {cv_score:.4f}")
    print(f"    Test PR-AUC (test design) : {test_score:.4f}")

    return {
        "model"      : "baseline_logreg",
        "experiment" : exp_name,
        "label"      : label,
        "cv_pr_auc"  : round(cv_score,  4),
        "test_pr_auc": round(test_score, 4),
    }

# =============================================================
# OPTUNA OBJECTIVE
# =============================================================
def make_objective(X_train, y_train, groups, n_splits, spw):
    """
    Returns an Optuna objective function.
    Optuna calls this function N_TRIALS times with different
    hyperparameter suggestions and maximizes PR-AUC.
    """
    def objective(trial):
        params = {
            # Tree structure
            "max_depth"       : trial.suggest_int("max_depth", 3, 8),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 20),

            # Regularization
            "reg_alpha"       : trial.suggest_float("reg_alpha",  1e-4, 10.0, log=True),
            "reg_lambda"      : trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),

            # Sampling (prevents overfitting)
            "subsample"       : trial.suggest_float("subsample",       0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),

            # Learning
            "learning_rate"   : trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "n_estimators"    : trial.suggest_int("n_estimators", 100, 600),

            # Fixed
            "scale_pos_weight": spw,
            "eval_metric"     : "aucpr",
            "random_state"    : RANDOM_SEED,
            "n_jobs"          : -1,
            "verbosity"       : 0,
        }

        model = xgb.XGBClassifier(**params)
        score = cv_pr_auc(model, X_train, y_train, groups, n_splits)
        return score

    return objective

# =============================================================
# MAIN TRAINING LOOP
# =============================================================
feature_cols = load_feature_cols()
all_results  = []
all_params   = {}

print("=" * 60)
print("PHASE 4 - STEP 5: TRAINING WITH OPTUNA")
print("=" * 60)
print(f"Features  : {len(feature_cols)}")
print(f"Labels    : {LABELS}")
print(f"N_TRIALS  : {N_TRIALS}")
print(f"Seed      : {RANDOM_SEED}")

for exp_name, exp_cfg in EXPERIMENTS.items():

    print("\n" + "=" * 60)
    print(f"EXPERIMENT {exp_name}: "
          f"train={exp_cfg['train_name']}, "
          f"test={exp_cfg['test_name']}")
    print("=" * 60)

    # Load splits
    train_df = pd.read_csv(os.path.join(DATA_DIR, exp_cfg["train"]))
    test_df  = pd.read_csv(os.path.join(DATA_DIR, exp_cfg["test"]))

    X_train = train_df[feature_cols].values
    X_test  = test_df[feature_cols].values
    groups  = train_df["run_id"].values

    # Determine CV folds from unique run_ids
    n_unique_groups = len(np.unique(groups))
    n_splits        = min(n_unique_groups, 5)
    print(f"\nUnique run_ids in train : {n_unique_groups}")
    print(f"GroupKFold n_splits     : {n_splits}")

    for label in LABELS:

        print(f"\n{'='*55}")
        print(f"  Label: {label}")
        print(f"{'='*55}")

        y_train = train_df[label].values
        y_test  = test_df[label].values
        spw     = get_spw(y_train)

        print(f"  Train positives : {y_train.sum():,} / {len(y_train):,} "
              f"({y_train.mean()*100:.1f}%)")
        print(f"  Test  positives : {y_test.sum():,} / {len(y_test):,} "
              f"({y_test.mean()*100:.1f}%)")
        print(f"  scale_pos_weight: {spw}")

        # -------------------------------------------------
        # BASELINE
        # -------------------------------------------------
        baseline_result = train_baseline(
            X_train, y_train, X_test, y_test,
            groups, n_splits, label, exp_name
        )
        all_results.append(baseline_result)

        # -------------------------------------------------
        # OPTUNA SEARCH
        # -------------------------------------------------
        print(f"\n  --- Optuna XGBoost ({N_TRIALS} trials) ---")

        study = optuna.create_study(
            direction   = "maximize",
            sampler     = optuna.samplers.TPESampler(seed=RANDOM_SEED),
            pruner      = optuna.pruners.MedianPruner(n_warmup_steps=10),
        )

        objective = make_objective(X_train, y_train, groups, n_splits, spw)

        study.optimize(
            objective,
            n_trials  = N_TRIALS,
            show_progress_bar = False,
        )

        best_params = study.best_params
        best_cv     = study.best_value

        print(f"  Best CV PR-AUC  : {best_cv:.4f}")
        print(f"  Best params     :")
        for k, v in best_params.items():
            print(f"    {k:<20}: {v}")

        # -------------------------------------------------
        # FINAL MODEL: retrain on ALL training data
        # with best params, then evaluate on test design
        # -------------------------------------------------
        print(f"\n  --- Final model on full training data ---")

        final_params = {
            **best_params,
            "scale_pos_weight": spw,
            "eval_metric"     : "aucpr",
            "random_state"    : RANDOM_SEED,
            "n_jobs"          : -1,
            "verbosity"       : 0,
        }

        final_model = xgb.XGBClassifier(**final_params)
        final_model.fit(X_train, y_train)

        # Predict probabilities on held-out test design
        test_proba  = final_model.predict_proba(X_test)[:, 1]
        test_pr_auc = average_precision_score(y_test, test_proba)

        print(f"  Test PR-AUC (on {exp_cfg['test_name']}): {test_pr_auc:.4f}")

        # -------------------------------------------------
        # SAVE MODEL
        # -------------------------------------------------
        model_key  = f"exp{exp_name}_{label}"
        model_path = os.path.join(
            MODELS_DIR, f"xgb_{model_key}.json"
        )
        final_model.save_model(model_path)
        print(f"  Model saved to: {model_path}")

        # -------------------------------------------------
        # SAVE BEST PARAMS
        # -------------------------------------------------
        all_params[model_key] = {
            **best_params,
            "scale_pos_weight": spw,
            "best_cv_pr_auc"  : round(best_cv,     4),
            "test_pr_auc"     : round(test_pr_auc,  4),
            "n_splits"        : n_splits,
            "experiment"      : exp_name,
            "label"           : label,
            "train_design"    : exp_cfg["train_name"],
            "test_design"     : exp_cfg["test_name"],
        }

        # -------------------------------------------------
        # SAVE PREDICTIONS for Step 6
        # -------------------------------------------------
        pred_df = pd.DataFrame({
            "y_true"       : y_test,
            "y_proba_xgb"  : test_proba,
        })
        pred_path = os.path.join(
            RESULTS_DIR, f"preds_{model_key}.csv"
        )
        pred_df.to_csv(pred_path, index=False)

        # Collect result
        all_results.append({
            "model"      : "xgboost_optuna",
            "experiment" : exp_name,
            "label"      : label,
            "cv_pr_auc"  : round(best_cv,     4),
            "test_pr_auc": round(test_pr_auc,  4),
        })

# =============================================================
# SAVE ALL PARAMS AND RESULTS
# =============================================================
params_path = os.path.join(RESULTS_DIR, "best_params.json")
with open(params_path, "w") as f:
    json.dump(all_params, f, indent=2)
print(f"\nBest params saved to: {params_path}")

results_df   = pd.DataFrame(all_results)
results_path = os.path.join(RESULTS_DIR, "05_training_results.csv")
results_df.to_csv(results_path, index=False)

# =============================================================
# FINAL SUMMARY TABLE
# =============================================================
print("\n" + "=" * 60)
print("FINAL TRAINING SUMMARY")
print("=" * 60)
print(results_df.to_string(index=False))

print("\n" + "=" * 60)
print("Step 5 COMPLETE. Paste the output and we move to Step 6.")
print("=" * 60)
