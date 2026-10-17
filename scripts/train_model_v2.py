"""
Phase 2 v2: retrain with normalised features.
Key change: use wns_norm (WNS/clock_period) as the
regression target instead of raw WNS.
This removes scale differences between gcd and ibex.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import (
    r2_score, mean_absolute_error,
    accuracy_score, f1_score,
    confusion_matrix, classification_report
)
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

DATA_DIR = Path.home() / "eda_agentic_ai" / "data"
PLOT_DIR = Path.home() / "eda_agentic_ai" / "notebooks"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

# normalised features: these are scale-independent
FEATURES_NORM = [
    # design settings
    "clock_period_ns",
    "core_utilization",
    # synthesis
    "synth_cell_count",
    "synth_nets",
    "area_per_cell",
    # floorplan normalised
    "fp_wns_norm",
    "fp_tns_norm",
    "fp_utilization",
    # placement normalised
    "gp_wns_norm",
    "gp_tns_norm",
    "gp_utilization",
    "resize_wns_norm",
    "resize_tns_norm",
    "resize_violations",
    # detailed placement
    "dp_utilization",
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
    "violations_per_cell",
]

CLF_TARGET = "has_violations"


def load_data(path):
    df = pd.read_csv(path)
    df["clock_period_ns"]  = pd.to_numeric(
        df["clock_period_ns"],  errors='coerce')
    df["core_utilization"] = pd.to_numeric(
        df["core_utilization"], errors='coerce')
    df[CLF_TARGET] = (df["setup_violations"] > 0).astype(int)
    return df


def get_X(df, features):
    available = [f for f in features if f in df.columns]
    missing   = [f for f in features if f not in df.columns]
    if missing:
        print(f"  Missing features: {missing}")
    X = df[available].copy()
    for col in X.columns:
        if X[col].isna().any():
            X[col] = X[col].fillna(X[col].median())
    return X


def train_and_evaluate(X_train, y_train, X_test, y_test,
                       target_name, feature_names, plot_dir):
    print(f"\nTarget: {target_name}")
    print(f"  Train: {y_train.min():.4f} to {y_train.max():.4f}")
    print(f"  Test : {y_test.min():.4f} to {y_test.max():.4f}")

    # Random Forest
    rf = RandomForestRegressor(
        n_estimators=300,
        max_depth=6,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict(X_test)
    r2_rf     = r2_score(y_test, y_pred_rf)
    mae_rf    = mean_absolute_error(y_test, y_pred_rf)
    print(f"  RF  : R²={r2_rf:.3f}  MAE={mae_rf:.4f}")

    # XGBoost
    xgb_m = xgb.XGBRegressor(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.5,
        reg_lambda=2.0,
        random_state=42,
        verbosity=0
    )
    xgb_m.fit(X_train, y_train)
    y_pred_xgb = xgb_m.predict(X_test)
    r2_xgb     = r2_score(y_test, y_pred_xgb)
    mae_xgb    = mean_absolute_error(y_test, y_pred_xgb)
    print(f"  XGB : R²={r2_xgb:.3f}  MAE={mae_xgb:.4f}")

    # prediction vs actual plot
    for name, y_pred, model in [("RF", y_pred_rf, rf),
                                  ("XGB", y_pred_xgb, xgb_m)]:
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.scatter(y_test, y_pred, alpha=0.8,
                   edgecolors='k', linewidths=0.5, s=70)
        mn = min(y_test.min(), y_pred.min())
        mx = max(y_test.max(), y_pred.max())
        ax.plot([mn, mx], [mn, mx], 'r--', label='Perfect')
        ax.set_xlabel(f'Actual {target_name}')
        ax.set_ylabel(f'Predicted {target_name}')
        ax.set_title(
            f'{name}: {target_name}\nR²={r2_score(y_test,y_pred):.3f}  '
            f'MAE={mean_absolute_error(y_test,y_pred):.4f}')
        ax.legend()
        plt.tight_layout()
        fname = f"v2_{name.lower()}_{target_name}_pred.png"
        plt.savefig(plot_dir / fname, dpi=150)
        plt.close()

        # feature importance
        imp     = model.feature_importances_
        idx     = np.argsort(imp)[::-1][:12]
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.bar(range(12), imp[idx])
        ax.set_xticks(range(12))
        ax.set_xticklabels(
            [feature_names[i] for i in idx],
            rotation=45, ha='right', fontsize=8)
        ax.set_title(f'{name} Feature Importance: {target_name}')
        plt.tight_layout()
        fname = f"v2_{name.lower()}_{target_name}_importance.png"
        plt.savefig(plot_dir / fname, dpi=150)
        plt.close()

    return {
        "rf_r2": r2_rf, "rf_mae": mae_rf,
        "xgb_r2": r2_xgb, "xgb_mae": mae_xgb,
        "y_pred_rf": y_pred_rf,
        "y_pred_xgb": y_pred_xgb
    }


def main():
    print("=" * 60)
    print("Phase 2 v2: Normalised Feature Training")
    print("=" * 60)

    df       = load_data(DATA_DIR / "all_runs_norm.csv")
    gcd_df   = df[df["design"] == "gcd"].copy()
    ibex_df  = df[df["design"] == "ibex"].copy()

    print(f"\nTrain: gcd  ({len(gcd_df)} rows)")
    print(f"Test : ibex ({len(ibex_df)} rows)")

    X_train       = get_X(gcd_df,  FEATURES_NORM)
    X_test        = get_X(ibex_df, FEATURES_NORM)
    feature_names = list(X_train.columns)
    print(f"Features: {len(feature_names)}")

    # regression on normalised targets
    print("\n" + "=" * 60)
    print("REGRESSION (normalised targets)")
    print("=" * 60)

    results = {}
    for target in ["wns_norm", "tns_norm",
                   "power_per_cell", "area_per_cell"]:
        results[target] = train_and_evaluate(
            X_train, gcd_df[target],
            X_test,  ibex_df[target],
            target, feature_names, PLOT_DIR
        )

    # classification
    print("\n" + "=" * 60)
    print("CLASSIFICATION")
    print("=" * 60)

    y_tr = gcd_df[CLF_TARGET]
    y_te = ibex_df[CLF_TARGET]

    print(f"Train: {(y_tr==0).sum()} clean, {(y_tr==1).sum()} violated")
    print(f"Test : {(y_te==0).sum()} clean, {(y_te==1).sum()} violated")

    for name, model in [
        ("RandomForest", RandomForestClassifier(
            n_estimators=300, min_samples_leaf=2,
            random_state=42, n_jobs=-1)),
        ("XGBoost", xgb.XGBClassifier(
            n_estimators=300, max_depth=4,
            learning_rate=0.03, random_state=42,
            verbosity=0, eval_metric='logloss'))
    ]:
        model.fit(X_train, y_tr)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_te, y_pred)
        f1  = f1_score(y_te, y_pred, zero_division=0)
        print(f"\n{name}: Acc={acc:.3f}  F1={f1:.3f}")
        print(classification_report(
            y_te, y_pred,
            target_names=['Clean', 'Violated'],
            zero_division=0))

        cm = confusion_matrix(y_te, y_pred)
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['Clean', 'Violated'],
                    yticklabels=['Clean', 'Violated'], ax=ax)
        ax.set_title(f'{name} Confusion Matrix v2')
        ax.set_ylabel('Actual')
        ax.set_xlabel('Predicted')
        plt.tight_layout()
        plt.savefig(
            PLOT_DIR / f"v2_{name.lower()}_confusion.png", dpi=150)
        plt.close()

    # final summary
    print("\n" + "=" * 60)
    print("FINAL SUMMARY v2")
    print("=" * 60)
    print(f"\n{'Target':<20} {'RF R²':>8} {'RF MAE':>10} "
          f"{'XGB R²':>8} {'XGB MAE':>10}")
    print("-" * 60)
    for t, r in results.items():
        print(f"{t:<20} {r['rf_r2']:>8.3f} {r['rf_mae']:>10.4f} "
              f"{r['xgb_r2']:>8.3f} {r['xgb_mae']:>10.4f}")

    print(f"\nPlots saved to: ~/eda_agentic_ai/notebooks/")
    print("Phase 2 v2 complete.")


if __name__ == "__main__":
    main()
