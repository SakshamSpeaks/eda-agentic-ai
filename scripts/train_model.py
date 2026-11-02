"""
Phase 2: Baseline ML models for timing and congestion prediction.

Strategy:
- Train on gcd runs (85 rows)
- Test on ibex runs (109 rows)
- Cross-design generalisation test

Targets (regression):  wns, tns, power_total_w, core_area_um2
Targets (classification): has_violations (1 if violations > 0)

Models: Random Forest, XGBoost
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # no display needed in WSL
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

# ── paths ──────────────────────────────────────────────────────────────
DATA_DIR = Path.home() / "eda_agentic_ai" / "data"
PLOT_DIR = Path.home() / "eda_agentic_ai" / "notebooks"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

# ── features ───────────────────────────────────────────────────────────
# Early stage features: stages 1 to 5
# These are what the model sees to predict final outcomes
FEATURES = [
    # design settings (the knobs we varied in the sweep)
    "clock_period_ns",
    "core_utilization",
    # synthesis stage 1
    "synth_cell_count",
    "synth_area_um2",
    "synth_nets",
    # floorplan stage 2
    "fp_wns",
    "fp_tns",
    "fp_utilization",
    "fp_core_area",
    # global placement stage 3
    "gp_wns",
    "gp_tns",
    "gp_cell_count",
    "gp_utilization",
    # resize stage 3
    "resize_violations",
    "resize_wns",
    "resize_tns",
    # detailed placement stage 3
    "dp_wirelength_est",
    "dp_displacement_max",
    "dp_utilization",
    # clock tree stage 4
    "cts_wns",
    "cts_tns",
    "cts_skew_setup",
    "cts_buffers",
    "cts_cell_count",
    # global routing stage 5
    "grt_wirelength",
    "grt_vias",
    "grt_wns",
    "grt_tns",
    "grt_utilization",
    "grt_overflow",
    # detailed routing stage 5
    "drc_errors_final",
    "route_wirelength",
    "route_vias",
    "drc_iter0",
]

# regression targets: continuous numbers to predict
REG_TARGETS = ["wns", "tns", "power_total_w", "core_area_um2"]

# classification target: will this design have violations?
CLF_TARGET = "has_violations"


# ── data loading ───────────────────────────────────────────────────────

def load_data(csv_path):
    df = pd.read_csv(csv_path)
    df["clock_period_ns"]  = pd.to_numeric(
        df["clock_period_ns"],  errors='coerce')
    df["core_utilization"] = pd.to_numeric(
        df["core_utilization"], errors='coerce')
    df[CLF_TARGET] = (df["setup_violations"] > 0).astype(int)
    return df


def get_X(df):
    available = [f for f in FEATURES if f in df.columns]
    X = df[available].copy()
    for col in X.columns:
        if X[col].isna().any():
            X[col] = X[col].fillna(X[col].median())
    return X


# ── plotting ───────────────────────────────────────────────────────────

def plot_pred_vs_actual(y_true, y_pred, target, filename):
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(y_true, y_pred, alpha=0.8,
               edgecolors='k', linewidths=0.5, s=60)
    mn = min(y_true.min(), min(y_pred))
    mx = max(y_true.max(), max(y_pred))
    ax.plot([mn, mx], [mn, mx], 'r--', label='Perfect')
    r2  = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    ax.set_title(f'{target}\nR²={r2:.3f}  MAE={mae:.4f}')
    ax.set_xlabel('Actual')
    ax.set_ylabel('Predicted')
    ax.legend()
    plt.tight_layout()
    plt.savefig(PLOT_DIR / filename, dpi=150)
    plt.close()
    print(f"  Saved: notebooks/{filename}")


def plot_feature_importance(model, feature_names, title, filename, top_n=15):
    imp     = model.feature_importances_
    indices = np.argsort(imp)[::-1][:top_n]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(range(top_n), imp[indices])
    ax.set_xticks(range(top_n))
    ax.set_xticklabels(
        [feature_names[i] for i in indices],
        rotation=45, ha='right', fontsize=8)
    ax.set_title(title)
    ax.set_ylabel('Importance')
    plt.tight_layout()
    plt.savefig(PLOT_DIR / filename, dpi=150)
    plt.close()
    print(f"  Saved: notebooks/{filename}")


def plot_confusion(y_true, y_pred, title, filename):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['No violation', 'Violation'],
                yticklabels=['No violation', 'Violation'],
                ax=ax)
    ax.set_title(title)
    ax.set_ylabel('Actual')
    ax.set_xlabel('Predicted')
    plt.tight_layout()
    plt.savefig(PLOT_DIR / filename, dpi=150)
    plt.close()
    print(f"  Saved: notebooks/{filename}")


def plot_wns_by_design(df_train, df_test,
                       y_pred_rf, y_pred_xgb, filename):
    """
    Show WNS actual vs predicted for each ibex run.
    This is the most intuitive plot for understanding
    cross-design generalisation.
    """
    fig, ax = plt.subplots(figsize=(12, 5))
    x = range(len(df_test))
    ax.plot(x, df_test["wns"].values,
            'ko-', label='Actual WNS', linewidth=2)
    ax.plot(x, y_pred_rf,
            'bs--', label='RF predicted', linewidth=1.5)
    ax.plot(x, y_pred_xgb,
            'r^-.', label='XGB predicted', linewidth=1.5)
    ax.axhline(0, color='gray', linestyle=':', linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels(
        [r['run'] for _, r in df_test.iterrows()],
        rotation=45, ha='right', fontsize=7)
    ax.set_ylabel('WNS (ns)')
    ax.set_title('WNS: Actual vs Predicted on ibex (test set)')
    ax.legend()
    plt.tight_layout()
    plt.savefig(PLOT_DIR / filename, dpi=150)
    plt.close()
    print(f"  Saved: notebooks/{filename}")


# ── main ───────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("Phase 2: ML Training and Evaluation")
    print("=" * 60)

    # load data
    all_df = load_data(DATA_DIR / "all_runs.csv")
    gcd_df = all_df[all_df["design"] == "gcd"].copy()
    ibex_df = all_df[all_df["design"] == "ibex"].copy()

    print(f"\nTraining set : gcd  ({len(gcd_df)} rows)")
    print(f"Test set     : ibex ({len(ibex_df)} rows)")

    X_train = get_X(gcd_df)
    X_test  = get_X(ibex_df)
    feature_names = list(X_train.columns)

    print(f"Features used: {len(feature_names)}")

    # ── regression ─────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("REGRESSION RESULTS")
    print("Train=gcd, Test=ibex (cross-design generalisation)")
    print("=" * 60)

    results = {}

    for target in REG_TARGETS:
        y_train = gcd_df[target]
        y_test  = ibex_df[target]

        print(f"\nTarget: {target}")
        print(f"  Train range: {y_train.min():.4f} to {y_train.max():.4f}")
        print(f"  Test  range: {y_test.min():.4f}  to {y_test.max():.4f}")

        # Random Forest
        rf = RandomForestRegressor(
            n_estimators=200,
            max_depth=None,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
        rf.fit(X_train, y_train)
        y_pred_rf = rf.predict(X_test)
        r2_rf  = r2_score(y_test, y_pred_rf)
        mae_rf = mean_absolute_error(y_test, y_pred_rf)
        print(f"  RandomForest : R²={r2_rf:.3f}  MAE={mae_rf:.4f}")

        # XGBoost
        xgb_model = xgb.XGBRegressor(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42,
            verbosity=0
        )
        xgb_model.fit(X_train, y_train)
        y_pred_xgb = xgb_model.predict(X_test)
        r2_xgb  = r2_score(y_test, y_pred_xgb)
        mae_xgb = mean_absolute_error(y_test, y_pred_xgb)
        print(f"  XGBoost      : R²={r2_xgb:.3f}  MAE={mae_xgb:.4f}")

        results[target] = {
            "rf_r2": r2_rf, "rf_mae": mae_rf,
            "xgb_r2": r2_xgb, "xgb_mae": mae_xgb,
            "rf_model": rf, "xgb_model": xgb_model,
            "y_pred_rf": y_pred_rf, "y_pred_xgb": y_pred_xgb
        }

        # plots
        plot_pred_vs_actual(
            y_test, y_pred_rf,
            f"RF: {target}",
            f"rf_{target}_pred_vs_actual.png"
        )
        plot_pred_vs_actual(
            y_test, y_pred_xgb,
            f"XGB: {target}",
            f"xgb_{target}_pred_vs_actual.png"
        )

    # feature importance for WNS (most important target)
    print("\nFeature importance for WNS prediction:")
    plot_feature_importance(
        results["wns"]["rf_model"],
        feature_names,
        "RF Feature Importance: WNS",
        "rf_wns_feature_importance.png"
    )
    plot_feature_importance(
        results["wns"]["xgb_model"],
        feature_names,
        "XGB Feature Importance: WNS",
        "xgb_wns_feature_importance.png"
    )

    # WNS per run plot
    plot_wns_by_design(
        gcd_df, ibex_df,
        results["wns"]["y_pred_rf"],
        results["wns"]["y_pred_xgb"],
        "wns_per_ibex_run.png"
    )

    # ── classification ─────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("CLASSIFICATION RESULTS")
    print("Predict: will this design have timing violations?")
    print("=" * 60)

    y_train_clf = gcd_df[CLF_TARGET]
    y_test_clf  = ibex_df[CLF_TARGET]

    print(f"\nTrain class balance:")
    print(f"  No violations: {(y_train_clf==0).sum()}")
    print(f"  Has violations: {(y_train_clf==1).sum()}")
    print(f"\nTest class balance:")
    print(f"  No violations: {(y_test_clf==0).sum()}")
    print(f"  Has violations: {(y_test_clf==1).sum()}")

    # Random Forest classifier
    rf_clf = RandomForestClassifier(
        n_estimators=200,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
    rf_clf.fit(X_train, y_train_clf)
    y_pred_rf_clf = rf_clf.predict(X_test)
    acc_rf = accuracy_score(y_test_clf, y_pred_rf_clf)
    f1_rf  = f1_score(y_test_clf, y_pred_rf_clf, zero_division=0)
    print(f"\nRandomForest : Acc={acc_rf:.3f}  F1={f1_rf:.3f}")
    print(classification_report(
        y_test_clf, y_pred_rf_clf,
        target_names=['No violation', 'Violation'],
        zero_division=0
    ))

    # XGBoost classifier
    xgb_clf = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        random_state=42,
        verbosity=0,
        eval_metric='logloss'
    )
    xgb_clf.fit(X_train, y_train_clf)
    y_pred_xgb_clf = xgb_clf.predict(X_test)
    acc_xgb = accuracy_score(y_test_clf, y_pred_xgb_clf)
    f1_xgb  = f1_score(y_test_clf, y_pred_xgb_clf, zero_division=0)
    print(f"XGBoost      : Acc={acc_xgb:.3f}  F1={f1_xgb:.3f}")
    print(classification_report(
        y_test_clf, y_pred_xgb_clf,
        target_names=['No violation', 'Violation'],
        zero_division=0
    ))

    # confusion matrices
    plot_confusion(
        y_test_clf, y_pred_rf_clf,
        "RF Confusion Matrix (ibex test set)",
        "rf_confusion_matrix.png"
    )
    plot_confusion(
        y_test_clf, y_pred_xgb_clf,
        "XGB Confusion Matrix (ibex test set)",
        "xgb_confusion_matrix.png"
    )

    # ── final summary ──────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("FINAL SUMMARY")
    print("=" * 60)
    print(f"\n{'Target':<20} {'RF R²':>8} {'RF MAE':>10} "
          f"{'XGB R²':>8} {'XGB MAE':>10}")
    print("-" * 60)
    for target in REG_TARGETS:
        r = results[target]
        print(f"{target:<20} {r['rf_r2']:>8.3f} {r['rf_mae']:>10.4f} "
              f"{r['xgb_r2']:>8.3f} {r['xgb_mae']:>10.4f}")

    print(f"\n{'Classification':<20} {'RF Acc':>8} {'RF F1':>8} "
          f"{'XGB Acc':>8} {'XGB F1':>8}")
    print("-" * 60)
    print(f"{'has_violations':<20} {acc_rf:>8.3f} {f1_rf:>8.3f} "
          f"{acc_xgb:>8.3f} {f1_xgb:>8.3f}")

    print(f"\nAll plots saved to: ~/eda_agentic_ai/notebooks/")
    print("\nPhase 2 complete.")


if __name__ == "__main__":
    main()
