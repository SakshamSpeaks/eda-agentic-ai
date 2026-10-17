"""
Phase 2 Complete Pipeline
=========================
Steps:
1. Load gcd and ibex data
2. Normalise all features (remove scale differences)
3. Train Random Forest and XGBoost with regularisation
4. Evaluate with cross-validation on training set
5. Final evaluation on test set (leave-one-design-out)
6. Save models and plots

Train: gcd + ibex (39 rows)
Test:  will be aes when available
For now: use 5-fold cross-validation within train set
         to estimate generalisation performance
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import joblib
import warnings
warnings.filterwarnings('ignore')

from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import (
    KFold, cross_val_score, cross_validate
)
from sklearn.metrics import (
    r2_score, mean_absolute_error,
    accuracy_score, f1_score,
    confusion_matrix, classification_report
)
from sklearn.pipeline import Pipeline
import xgboost as xgb

# ── paths ──────────────────────────────────────────────────────────────
BASE     = Path.home() / "eda_agentic_ai"
DATA_DIR = BASE / "data"
PLOT_DIR = BASE / "notebooks"
MDL_DIR  = BASE / "models"
PLOT_DIR.mkdir(parents=True, exist_ok=True)
MDL_DIR.mkdir(parents=True, exist_ok=True)

# ── raw features to keep before normalisation ──────────────────────────
RAW_FEATURES = [
    # settings
    "clock_period_ns",
    "core_utilization",
    # synthesis
    "synth_cell_count",
    "synth_area_um2",
    "synth_nets",
    # floorplan
    "fp_wns",
    "fp_tns",
    "fp_utilization",
    "fp_core_area",
    # global placement
    "gp_wns",
    "gp_tns",
    "gp_cell_count",
    "gp_utilization",
    # resize
    "resize_violations",
    "resize_wns",
    "resize_tns",
    # detailed placement
    "dp_wirelength_est",
    "dp_displacement_max",
    "dp_utilization",
    # cts
    "cts_wns",
    "cts_tns",
    "cts_skew_setup",
    "cts_buffers",
    "cts_cell_count",
    # global routing
    "grt_wirelength",
    "grt_vias",
    "grt_wns",
    "grt_tns",
    "grt_utilization",
    "grt_overflow",
    # detailed routing
    "drc_errors_final",
    "route_wirelength",
    "route_vias",
    "drc_iter0",
]

# ── targets ────────────────────────────────────────────────────────────
# We predict normalised targets so they are scale-independent
# The model predicts wns_norm = wns / clock_period
# We convert back to real WNS after prediction
REG_TARGETS = [
    "wns_norm",          # WNS / clock_period
    "tns_per_path",      # TNS / (violations + 1) avg slack per path
    "power_per_cell",    # total power / cell count
]
CLF_TARGET = "has_violations"


# ── step 1: load data ──────────────────────────────────────────────────

def load_raw(data_dir):
    """Load gcd and ibex CSVs and combine."""
    gcd_path  = data_dir / "runs.csv"
    ibex_path = data_dir / "ibex_runs.csv"

    gcd  = pd.read_csv(gcd_path)
    ibex = pd.read_csv(ibex_path)

    gcd["design_source"]  = "gcd"
    ibex["design_source"] = "ibex"

    df = pd.concat([gcd, ibex], ignore_index=True)
    df["clock_period_ns"]  = pd.to_numeric(
        df["clock_period_ns"],  errors='coerce')
    df["core_utilization"] = pd.to_numeric(
        df["core_utilization"], errors='coerce')

    print(f"Loaded: gcd={len(gcd)} rows, ibex={len(ibex)} rows")
    print(f"Combined: {len(df)} rows, {len(df.columns)} columns")
    return df


# ── step 2: normalisation ──────────────────────────────────────────────

def normalise(df):
    """
    Create normalised features that are scale-independent.
    Every normalised feature divides by a design-specific constant
    so that gcd and ibex become comparable.
    """
    out = df.copy()

    clk   = df["clock_period_ns"].replace(0, np.nan)
    cells = df["synth_cell_count"].replace(0, np.nan)

    # ── timing features / clock_period ────────────────────────────────
    # A WNS of -0.1ns on a 0.35ns clock is much worse than
    # -0.1ns on a 2.2ns clock. Dividing removes this difference.
    for col in ["fp_wns", "fp_tns",
                "gp_wns", "gp_tns",
                "resize_wns", "resize_tns",
                "cts_wns", "cts_tns",
                "grt_wns", "grt_tns",
                "wns", "tns"]:
        if col in df.columns:
            out[f"{col}_norm"] = df[col] / clk

    # ── area and wire features / cell count ───────────────────────────
    # Removes the size difference between gcd (500 cells)
    # and ibex (15000 cells)
    out["area_per_cell"]     = df["synth_area_um2"]    / cells
    out["wirelength_per_cell"] = df["grt_wirelength"]  / cells
    out["route_wl_per_cell"] = df["route_wirelength"]  / cells
    out["fp_area_per_cell"]  = df["fp_core_area"]      / cells

    # ── power / cell count ────────────────────────────────────────────
    out["power_per_cell"]    = df["power_total_w"]     / cells

    # ── violations / cell count ───────────────────────────────────────
    out["violations_per_cell"] = df["setup_violations"] / cells

    # ── TNS per path (average slack per violating path) ───────────────
    # TNS / violations gives average severity per path
    # Add 1 to avoid division by zero when violations=0
    out["tns_per_path"] = (
        df["tns"] / (df["setup_violations"] + 1)
    )

    # ── buffer ratios ─────────────────────────────────────────────────
    out["cts_buffer_ratio"] = (
        df["cts_buffers"] / df["cts_cell_count"].replace(0, np.nan)
    )
    out["buffer_growth"] = (
        df["buffers_final"] / df["synth_cell_count"].replace(0, np.nan)
    )

    # ── utilization change ────────────────────────────────────────────
    out["util_delta"] = df["final_utilization"] - df["fp_utilization"]

    # ── classification target ─────────────────────────────────────────
    out[CLF_TARGET] = (df["setup_violations"] > 0).astype(int)

    # fill any NaN from division with 0
    norm_cols = [c for c in out.columns if c not in df.columns]
    out[norm_cols] = out[norm_cols].fillna(0)

    print(f"\nNormalisation complete")
    print(f"Added {len(norm_cols)} normalised columns")
    print(f"Total columns: {len(out.columns)}")
    return out


# ── step 3: feature selection ──────────────────────────────────────────

FEATURES_NORM = [
    # design settings (scale-invariant by nature)
    "clock_period_ns",
    "core_utilization",

    # synthesis (cell count is raw but used as denominator elsewhere)
    "synth_cell_count",
    "synth_nets",
    "area_per_cell",

    # floorplan normalised
    "fp_wns_norm",
    "fp_tns_norm",
    "fp_utilization",
    "fp_area_per_cell",

    # placement normalised
    "gp_wns_norm",
    "gp_tns_norm",
    "gp_utilization",
    "resize_wns_norm",
    "resize_tns_norm",
    "resize_violations",
    "dp_utilization",
    "dp_displacement_max",
    "wirelength_per_cell",

    # clock tree normalised
    "cts_wns_norm",
    "cts_tns_norm",
    "cts_skew_setup",
    "cts_buffer_ratio",

    # global routing normalised
    "grt_wns_norm",
    "grt_tns_norm",
    "grt_utilization",
    "grt_overflow",
    "route_wl_per_cell",

    # detailed routing
    "drc_errors_final",
    "drc_iter0",

    # derived
    "util_delta",
    "buffer_growth",
    "violations_per_cell",
]


def get_X(df, features=FEATURES_NORM):
    """Extract feature matrix, fill NaN with median."""
    available = [f for f in features if f in df.columns]
    missing   = [f for f in features if f not in df.columns]
    if missing:
        print(f"  Warning: missing {len(missing)} features: {missing[:5]}...")
    X = df[available].copy()
    for col in X.columns:
        if X[col].isna().any():
            X[col] = X[col].fillna(X[col].median())
    return X


# ── step 4: cross-validation on training set ───────────────────────────

def cross_validate_model(model, X, y, target_name, n_splits=5):
    """
    5-fold cross-validation on the training set.
    This gives an honest estimate of generalisation
    without touching the test set.
    Why 5 folds: with 39 rows, 5 folds gives
    ~31 train / ~8 test per fold. Small but usable.
    """
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    cv_r2  = cross_val_score(model, X, y, cv=kf, scoring='r2')
    cv_mae = cross_val_score(
        model, X, y, cv=kf,
        scoring='neg_mean_absolute_error')

    print(f"  {n_splits}-fold CV on training set:")
    print(f"    R²  scores: {cv_r2.round(3)}")
    print(f"    R²  mean  : {cv_r2.mean():.3f} ± {cv_r2.std():.3f}")
    print(f"    MAE scores: {(-cv_mae).round(4)}")
    print(f"    MAE mean  : {(-cv_mae).mean():.4f} ± {(-cv_mae).std():.4f}")
    return cv_r2.mean(), (-cv_mae).mean()


# ── step 5: build models ───────────────────────────────────────────────

def build_rf_regressor():
    """
    Random Forest with regularisation for small datasets.
    max_depth=5: prevents deep trees that memorise data
    min_samples_leaf=3: each leaf needs 3+ samples
    max_features='sqrt': each tree sees sqrt(n_features)
    """
    return RandomForestRegressor(
        n_estimators=500,
        max_depth=5,
        min_samples_leaf=3,
        max_features='sqrt',
        random_state=42,
        n_jobs=-1
    )


def build_xgb_regressor():
    """
    XGBoost with strong regularisation.
    learning_rate=0.01: very slow learning, less overfitting
    max_depth=3: shallow trees
    reg_alpha=1.0: L1 regularisation (sparsity)
    reg_lambda=2.0: L2 regularisation (weight decay)
    subsample=0.7: each tree sees 70% of rows
    """
    return xgb.XGBRegressor(
        n_estimators=500,
        max_depth=3,
        learning_rate=0.01,
        subsample=0.7,
        colsample_bytree=0.7,
        reg_alpha=1.0,
        reg_lambda=2.0,
        random_state=42,
        verbosity=0
    )


def build_rf_classifier():
    return RandomForestClassifier(
        n_estimators=500,
        max_depth=5,
        min_samples_leaf=3,
        max_features='sqrt',
        random_state=42,
        n_jobs=-1
    )


def build_xgb_classifier():
    return xgb.XGBClassifier(
        n_estimators=500,
        max_depth=3,
        learning_rate=0.01,
        subsample=0.7,
        colsample_bytree=0.7,
        reg_alpha=1.0,
        reg_lambda=2.0,
        random_state=42,
        verbosity=0,
        eval_metric='logloss'
    )


# ── step 6: plots ──────────────────────────────────────────────────────

def plot_pred_actual(y_true, y_pred, title, fname):
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(y_true, y_pred, alpha=0.8,
               edgecolors='k', linewidths=0.5, s=70)
    mn = min(float(y_true.min()), float(y_pred.min()))
    mx = max(float(y_true.max()), float(y_pred.max()))
    ax.plot([mn, mx], [mn, mx], 'r--', label='Perfect')
    r2  = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    ax.set_title(f'{title}\nR²={r2:.3f}  MAE={mae:.4f}')
    ax.set_xlabel('Actual')
    ax.set_ylabel('Predicted')
    ax.legend()
    plt.tight_layout()
    plt.savefig(PLOT_DIR / fname, dpi=150)
    plt.close()
    print(f"  Plot: notebooks/{fname}")


def plot_importance(model, names, title, fname, top_n=15):
    imp = model.feature_importances_
    idx = np.argsort(imp)[::-1][:top_n]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(range(top_n), imp[idx])
    ax.set_xticks(range(top_n))
    ax.set_xticklabels(
        [names[i] for i in idx],
        rotation=45, ha='right', fontsize=8)
    ax.set_title(title)
    ax.set_ylabel('Importance')
    plt.tight_layout()
    plt.savefig(PLOT_DIR / fname, dpi=150)
    plt.close()
    print(f"  Plot: notebooks/{fname}")


def plot_cv_scores(cv_scores, title, fname):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(range(1, len(cv_scores)+1), cv_scores,
           color=['green' if s > 0 else 'red' for s in cv_scores])
    ax.axhline(cv_scores.mean(), color='blue',
               linestyle='--', label=f'Mean={cv_scores.mean():.3f}')
    ax.set_xlabel('Fold')
    ax.set_ylabel('R²')
    ax.set_title(title)
    ax.legend()
    plt.tight_layout()
    plt.savefig(PLOT_DIR / fname, dpi=150)
    plt.close()
    print(f"  Plot: notebooks/{fname}")


def plot_confusion(y_true, y_pred, title, fname):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Clean', 'Violated'],
                yticklabels=['Clean', 'Violated'], ax=ax)
    ax.set_title(title)
    ax.set_ylabel('Actual')
    ax.set_xlabel('Predicted')
    plt.tight_layout()
    plt.savefig(PLOT_DIR / fname, dpi=150)
    plt.close()
    print(f"  Plot: notebooks/{fname}")


def plot_wns_comparison(df_train, y_pred_rf, y_pred_xgb,
                        title, fname):
    """Show actual vs predicted WNS for every run."""
    runs   = [r.replace('ibex_', '').replace('util', 'u')
              .replace('_clk', '_c') for r in df_train['run']]
    actual = df_train['wns_norm'].values
    x      = range(len(runs))

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(x, actual,      'ko-', label='Actual',    lw=2)
    ax.plot(x, y_pred_rf,   'bs--', label='RF pred',  lw=1.5)
    ax.plot(x, y_pred_xgb,  'r^-.', label='XGB pred', lw=1.5)
    ax.axhline(0, color='gray', linestyle=':', lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(runs, rotation=60, ha='right', fontsize=7)
    ax.set_ylabel('WNS / clock_period')
    ax.set_title(title)
    ax.legend()
    plt.tight_layout()
    plt.savefig(PLOT_DIR / fname, dpi=150)
    plt.close()
    print(f"  Plot: notebooks/{fname}")


# ── step 7: save models ────────────────────────────────────────────────

def save_model(model, name):
    path = MDL_DIR / f"{name}.joblib"
    joblib.dump(model, path)
    print(f"  Saved model: models/{name}.joblib")


# ── main ───────────────────────────────────────────────────────────────

def main():
    print("=" * 65)
    print("Phase 2: Complete ML Pipeline")
    print("Train: gcd + ibex   |   CV: 5-fold on train set")
    print("Test:  aes (when available)")
    print("=" * 65)

    # ── load and normalise ─────────────────────────────────────────────
    print("\n[1/4] Loading and normalising data...")
    df_raw  = load_raw(DATA_DIR)
    df      = normalise(df_raw)
    df.to_csv(DATA_DIR / "train_normalised.csv", index=False)
    print(f"Saved: data/train_normalised.csv")

    # ── prepare features and targets ───────────────────────────────────
    X      = get_X(df)
    y_dict = {t: df[t] for t in REG_TARGETS if t in df.columns}
    y_clf  = df[CLF_TARGET]

    feat_names = list(X.columns)
    print(f"\nFeature matrix: {X.shape[0]} rows × {X.shape[1]} features")

    print("\nTarget statistics:")
    for t, y in y_dict.items():
        print(f"  {t:<20} min={y.min():.4f}  "
              f"max={y.max():.4f}  mean={y.mean():.4f}")
    print(f"  {CLF_TARGET:<20} "
          f"clean={( y_clf==0).sum()}  "
          f"violated={(y_clf==1).sum()}")

    # ── regression ─────────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("[2/4] REGRESSION")
    print("=" * 65)

    reg_results = {}

    for target, y in y_dict.items():
        print(f"\n{'─'*50}")
        print(f"Target: {target}")
        print(f"{'─'*50}")

        for model_name, model in [
            ("RandomForest", build_rf_regressor()),
            ("XGBoost",      build_xgb_regressor()),
        ]:
            print(f"\n  {model_name}")

            # cross-validation
            kf = KFold(n_splits=5, shuffle=True, random_state=42)
            cv_r2 = cross_val_score(
                model, X, y, cv=kf, scoring='r2')
            cv_mae = cross_val_score(
                model, X, y, cv=kf,
                scoring='neg_mean_absolute_error')

            print(f"  5-fold CV R²  : "
                  f"{cv_r2.round(3)}  "
                  f"mean={cv_r2.mean():.3f}±{cv_r2.std():.3f}")
            print(f"  5-fold CV MAE : "
                  f"mean={(-cv_mae).mean():.4f}±{(-cv_mae).std():.4f}")

            # plot CV scores
            plot_cv_scores(
                cv_r2,
                f'{model_name} 5-fold CV R²: {target}',
                f'cv_{model_name.lower()}_{target}.png'
            )

            # train on full training set
            model.fit(X, y)
            y_pred = model.predict(X)

            train_r2  = r2_score(y, y_pred)
            train_mae = mean_absolute_error(y, y_pred)
            print(f"  Train R²  : {train_r2:.3f}")
            print(f"  Train MAE : {train_mae:.4f}")

            if train_r2 > 0.98 and cv_r2.mean() < 0.5:
                print(f"  WARNING: train R²={train_r2:.3f} but "
                      f"CV R²={cv_r2.mean():.3f} → possible overfit")

            # prediction plot on training data
            plot_pred_actual(
                y, y_pred,
                f'{model_name}: {target} (train)',
                f'train_{model_name.lower()}_{target}.png'
            )

            # feature importance
            plot_importance(
                model, feat_names,
                f'{model_name} Importance: {target}',
                f'imp_{model_name.lower()}_{target}.png'
            )

            # save model
            save_model(model, f'{model_name.lower()}_{target}')

            key = f"{model_name}_{target}"
            reg_results[key] = {
                "cv_r2_mean":  cv_r2.mean(),
                "cv_r2_std":   cv_r2.std(),
                "cv_mae_mean": (-cv_mae).mean(),
                "train_r2":    train_r2,
                "model":       model,
                "y_pred":      y_pred,
            }

    # WNS comparison plot across all runs
    plot_wns_comparison(
        df,
        reg_results["RandomForest_wns_norm"]["y_pred"],
        reg_results["XGBoost_wns_norm"]["y_pred"],
        "WNS_norm: Actual vs Predicted (train set)",
        "wns_norm_comparison_train.png"
    )

    # ── classification ─────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("[3/4] CLASSIFICATION")
    print("Predict: will this run have timing violations?")
    print("=" * 65)

    clf_results = {}

    for model_name, model in [
        ("RandomForest", build_rf_classifier()),
        ("XGBoost",      build_xgb_classifier()),
    ]:
        print(f"\n  {model_name}")

        # CV accuracy
        kf       = KFold(n_splits=5, shuffle=True, random_state=42)
        cv_acc   = cross_val_score(
            model, X, y_clf, cv=kf, scoring='accuracy')
        cv_f1    = cross_val_score(
            model, X, y_clf, cv=kf, scoring='f1')
        print(f"  5-fold CV Acc : "
              f"mean={cv_acc.mean():.3f}±{cv_acc.std():.3f}")
        print(f"  5-fold CV F1  : "
              f"mean={cv_f1.mean():.3f}±{cv_f1.std():.3f}")

        # train on full set
        model.fit(X, y_clf)
        y_pred_clf = model.predict(X)
        print(f"  Train Acc: {accuracy_score(y_clf,y_pred_clf):.3f}")
        print(f"  Train F1 : {f1_score(y_clf,y_pred_clf):.3f}")
        print(classification_report(
            y_clf, y_pred_clf,
            target_names=['Clean', 'Violated'],
            zero_division=0
        ))

        plot_confusion(
            y_clf, y_pred_clf,
            f'{model_name} Confusion Matrix (train)',
            f'conf_{model_name.lower()}_train.png'
        )
        save_model(model, f'{model_name.lower()}_classifier')

        clf_results[model_name] = {
            "cv_acc": cv_acc.mean(),
            "cv_f1":  cv_f1.mean(),
            "model":  model,
        }

    # ── summary ────────────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("[4/4] FINAL SUMMARY")
    print("=" * 65)

    print(f"\n{'Model+Target':<35} {'CV R²':>8} {'CV MAE':>10} "
          f"{'Train R²':>9}")
    print("-" * 65)
    for key, r in reg_results.items():
        print(f"{key:<35} {r['cv_r2_mean']:>8.3f} "
              f"{r['cv_mae_mean']:>10.4f} "
              f"{r['train_r2']:>9.3f}")

    print(f"\n{'Model':<20} {'CV Acc':>8} {'CV F1':>8}")
    print("-" * 40)
    for name, r in clf_results.items():
        print(f"{name:<20} {r['cv_acc']:>8.3f} {r['cv_f1']:>8.3f}")

    print("\n" + "=" * 65)
    print("INTERPRETATION GUIDE")
    print("=" * 65)
    print("""
CV R² > 0.80  : strong generalisation, model learned real patterns
CV R² 0.50-0.80: moderate, useful but add more training data
CV R² < 0.50  : weak, need more data or better features
CV R² negative : worse than predicting the mean

If Train R² >> CV R²: overfitting detected
  → increase min_samples_leaf, decrease max_depth

If Train R² ≈ CV R²: good balance of bias/variance

Next step: collect aes sweep data and test on aes
as a completely unseen design.
    """)

    print(f"Models saved to : ~/eda_agentic_ai/models/")
    print(f"Plots saved to  : ~/eda_agentic_ai/notebooks/")
    print("\nPhase 2 pipeline complete.")


if __name__ == "__main__":
    main()
