"""
Retrain Phase 2 models on full 231-row dataset.
Uses train_all_norm.csv which includes gcd + ibex extended runs.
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
from sklearn.model_selection import KFold, cross_val_score
from sklearn.metrics import (
    r2_score, mean_absolute_error,
    accuracy_score, f1_score,
    confusion_matrix, classification_report
)
import xgboost as xgb

DATA = Path.home() / "eda_agentic_ai" / "data"
PLOT = Path.home() / "eda_agentic_ai" / "notebooks"
MDL  = Path.home() / "eda_agentic_ai" / "models"
PLOT.mkdir(exist_ok=True)
MDL.mkdir(exist_ok=True)

FEATURES = [
    "clock_period_ns", "core_utilization",
    "synth_cell_count", "synth_nets", "area_per_cell",
    "fp_wns_norm", "fp_tns_norm", "fp_utilization", "fp_area_per_cell",
    "gp_wns_norm", "gp_tns_norm", "gp_utilization",
    "resize_wns_norm", "resize_tns_norm", "resize_violations",
    "dp_utilization", "dp_displacement_max", "wirelength_per_cell",
    "cts_wns_norm", "cts_tns_norm", "cts_skew_setup", "cts_buffer_ratio",
    "grt_wns_norm", "grt_tns_norm", "grt_utilization",
    "grt_overflow", "route_wl_per_cell",
    "drc_errors_final", "drc_iter0",
    "util_delta", "buffer_growth", "violations_per_cell",
]

REG_TARGETS = ["wns_norm", "tns_per_path", "power_per_cell"]
CLF_TARGET  = "has_violations"


def get_X(df):
    avail = [f for f in FEATURES if f in df.columns]
    X = df[avail].copy()
    for c in X.columns:
        if X[c].isna().any():
            X[c] = X[c].fillna(X[c].median())
    return X


def rf_reg():
    return RandomForestRegressor(
        n_estimators=500, max_depth=5,
        min_samples_leaf=3, max_features='sqrt',
        random_state=42, n_jobs=-1)

def xgb_reg():
    return xgb.XGBRegressor(
        n_estimators=500, max_depth=3,
        learning_rate=0.01, subsample=0.7,
        colsample_bytree=0.7, reg_alpha=1.0,
        reg_lambda=2.0, random_state=42, verbosity=0)

def rf_clf():
    return RandomForestClassifier(
        n_estimators=500, max_depth=5,
        min_samples_leaf=3, max_features='sqrt',
        random_state=42, n_jobs=-1)

def xgb_clf():
    return xgb.XGBClassifier(
        n_estimators=500, max_depth=3,
        learning_rate=0.01, subsample=0.7,
        colsample_bytree=0.7, reg_alpha=1.0,
        reg_lambda=2.0, random_state=42,
        verbosity=0, eval_metric='logloss')


def plot_pred(y_true, y_pred, title, fname):
    fig, ax = plt.subplots(figsize=(6,5))
    ax.scatter(y_true, y_pred, alpha=0.6,
               edgecolors='k', linewidths=0.3, s=50)
    mn = min(float(y_true.min()), float(y_pred.min()))
    mx = max(float(y_true.max()), float(y_pred.max()))
    ax.plot([mn,mx],[mn,mx],'r--',label='Perfect')
    r2  = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    ax.set_title(f'{title}\nR²={r2:.3f}  MAE={mae:.4f}')
    ax.set_xlabel('Actual')
    ax.set_ylabel('Predicted')
    ax.legend()
    plt.tight_layout()
    plt.savefig(PLOT/fname, dpi=150)
    plt.close()


def plot_importance(model, names, title, fname):
    imp = model.feature_importances_
    idx = np.argsort(imp)[::-1][:15]
    fig, ax = plt.subplots(figsize=(10,5))
    ax.bar(range(15), imp[idx])
    ax.set_xticks(range(15))
    ax.set_xticklabels([names[i] for i in idx],
                       rotation=45, ha='right', fontsize=8)
    ax.set_title(title)
    ax.set_ylabel('Importance')
    plt.tight_layout()
    plt.savefig(PLOT/fname, dpi=150)
    plt.close()


def plot_confusion(y_true, y_pred, title, fname):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5,4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Clean','Violated'],
                yticklabels=['Clean','Violated'], ax=ax)
    ax.set_title(title)
    ax.set_ylabel('Actual')
    ax.set_xlabel('Predicted')
    plt.tight_layout()
    plt.savefig(PLOT/fname, dpi=150)
    plt.close()


def main():
    print("="*60)
    print("Retraining on 231-row dataset (gcd + ibex extended)")
    print("="*60)

    df = pd.read_csv(DATA / "train_all_norm.csv")
    df["clock_period_ns"]  = pd.to_numeric(
        df["clock_period_ns"],  errors='coerce')
    df["core_utilization"] = pd.to_numeric(
        df["core_utilization"], errors='coerce')

    X = get_X(df)
    feat_names = list(X.columns)

    print(f"\nDataset: {len(df)} rows × {len(X.columns)} features")
    print(f"gcd rows : {(df['design']=='gcd').sum()}")
    print(f"ibex rows: {(df['design']=='ibex').sum()}")

    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    # ── regression ────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("REGRESSION (5-fold CV)")
    print("="*60)

    reg_results = {}
    for target in REG_TARGETS:
        if target not in df.columns:
            print(f"  {target}: MISSING, skip")
            continue
        y = df[target]
        print(f"\nTarget: {target}")
        print(f"  Range: {y.min():.4f} to {y.max():.4f}")

        for name, model in [("RF", rf_reg()), ("XGB", xgb_reg())]:
            cv_r2  = cross_val_score(model, X, y, cv=kf, scoring='r2')
            cv_mae = cross_val_score(
                model, X, y, cv=kf,
                scoring='neg_mean_absolute_error')
            print(f"  {name}: CV R²={cv_r2.mean():.3f}±{cv_r2.std():.3f}  "
                  f"MAE={(-cv_mae).mean():.4f}")

            model.fit(X, y)
            y_pred    = model.predict(X)
            train_r2  = r2_score(y, y_pred)
            print(f"      Train R²={train_r2:.3f}  "
                  f"{'⚠ overfit' if train_r2 - cv_r2.mean() > 0.2 else 'OK'}")

            plot_pred(y, y_pred,
                      f"{name}: {target} (n=231)",
                      f"v3_{name.lower()}_{target}.png")

            if target == "wns_norm":
                plot_importance(
                    model, feat_names,
                    f"{name} Feature Importance: WNS (n=231)",
                    f"v3_imp_{name.lower()}_wns.png")
                joblib.dump(model,
                    MDL / f"v3_{name.lower()}_wns.joblib")
                print(f"      Model saved: models/v3_{name.lower()}_wns.joblib")

            reg_results[f"{name}_{target}"] = {
                "cv_r2": cv_r2.mean(),
                "cv_mae": (-cv_mae).mean(),
                "train_r2": train_r2
            }

    # ── classification ────────────────────────────────────────────────
    print("\n" + "="*60)
    print("CLASSIFICATION")
    print("="*60)

    y_clf = df[CLF_TARGET]
    print(f"Clean    : {(y_clf==0).sum()}")
    print(f"Violated : {(y_clf==1).sum()}")

    clf_results = {}
    for name, model in [("RF", rf_clf()), ("XGB", xgb_clf())]:
        cv_acc = cross_val_score(
            model, X, y_clf, cv=kf, scoring='accuracy')
        cv_f1  = cross_val_score(
            model, X, y_clf, cv=kf, scoring='f1')
        print(f"\n{name}: CV Acc={cv_acc.mean():.3f}±{cv_acc.std():.3f}  "
              f"F1={cv_f1.mean():.3f}±{cv_f1.std():.3f}")

        model.fit(X, y_clf)
        y_pred = model.predict(X)
        print(f"  Train Acc={accuracy_score(y_clf,y_pred):.3f}  "
              f"F1={f1_score(y_clf,y_pred):.3f}")
        print(classification_report(
            y_clf, y_pred,
            target_names=['Clean','Violated'],
            zero_division=0))

        plot_confusion(
            y_clf, y_pred,
            f"{name} Confusion (n=231)",
            f"v3_conf_{name.lower()}.png")
        joblib.dump(model, MDL/f"v3_{name.lower()}_clf.joblib")

        clf_results[name] = {
            "cv_acc": cv_acc.mean(),
            "cv_f1":  cv_f1.mean()
        }

    # ── summary ───────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("FINAL SUMMARY (n=231 rows)")
    print("="*60)
    print(f"\n{'Model+Target':<30} {'CV R²':>8} {'CV MAE':>10} "
          f"{'Train R²':>9}")
    print("-"*60)
    for k, r in reg_results.items():
        print(f"{k:<30} {r['cv_r2']:>8.3f} "
              f"{r['cv_mae']:>10.4f} {r['train_r2']:>9.3f}")

    print(f"\n{'Model':<15} {'CV Acc':>8} {'CV F1':>8}")
    print("-"*35)
    for n, r in clf_results.items():
        print(f"{n:<15} {r['cv_acc']:>8.3f} {r['cv_f1']:>8.3f}")

    print("\n" + "="*60)
    print("IMPROVEMENT vs PREVIOUS (39 rows)")
    print("="*60)
    prev = {"RF_wns_norm": 0.926, "XGB_wns_norm": 0.476}
    for k, r in reg_results.items():
        if k in prev:
            delta = r['cv_r2'] - prev[k]
            arrow = "▲" if delta > 0 else "▼"
            print(f"  {k}: {prev[k]:.3f} → {r['cv_r2']:.3f} "
                  f"{arrow} {abs(delta):.3f}")

    print(f"\nModels saved to: ~/eda_agentic_ai/models/")
    print(f"Plots saved to : ~/eda_agentic_ai/notebooks/")
    print("\nNext step: run aes sweep and test on aes as held-out set")

if __name__ == "__main__":
    main()
