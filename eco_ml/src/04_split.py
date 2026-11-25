# =============================================================
# Phase 4 - Step 4: Design-wise Train/Test Split
# =============================================================
# We split by DESIGN, not randomly.
# Experiment A: train=ibex, test=gcd
# Experiment B: train=gcd,  test=ibex
#
# Why not random split?
# Rows from the same design share the same before_tns,
# before_wns, before_violations. A random split leaks this
# shared structure across train and test, giving inflated
# scores that do not reflect real cross-design performance.
# =============================================================

import pandas as pd
import numpy as np
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# =============================================================
# CONFIG
# =============================================================
DATA_PATH  = "/home/ysaksham/eda_agentic_ai/eco_ml/data/eco_labeled.csv"
OUTPUT_DIR = "/home/ysaksham/eda_agentic_ai/eco_ml/data"
PLOTS_DIR  = "/home/ysaksham/eda_agentic_ai/eco_ml/outputs/plots"
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR,  exist_ok=True)

# Columns that are keys or targets -> never go into feature matrix X
NON_FEATURE_COLS = [
    "design", "run_id",
    "improvement_tns",
    "y_help", "y_strong"
]

# =============================================================
# 1. LOAD LABELED FILE
# =============================================================
print("=" * 60)
print("1. LOADING LABELED FILE")
print("=" * 60)
df = pd.read_csv(DATA_PATH)
print(f"Shape  : {df.shape}")
print(f"Columns: {df.columns.tolist()}")

# Confirm labels exist
assert "y_help"   in df.columns, "y_help missing"
assert "y_strong" in df.columns, "y_strong missing"
assert "design"   in df.columns, "design missing"
assert "run_id"   in df.columns, "run_id missing"
print("\nAll required columns present.")

# =============================================================
# 2. DEFINE FEATURE COLUMNS
# =============================================================
print("\n" + "=" * 60)
print("2. FEATURE COLUMNS")
print("=" * 60)

feature_cols = [c for c in df.columns if c not in NON_FEATURE_COLS]
print(f"Number of features: {len(feature_cols)}")
print("Feature list:")
for i, col in enumerate(feature_cols, 1):
    print(f"  {i:2d}. {col}")

# =============================================================
# 3. CREATE EXPERIMENT A: train=ibex, test=gcd
# =============================================================
print("\n" + "=" * 60)
print("3. EXPERIMENT A: train=ibex, test=gcd")
print("=" * 60)

train_A = df[df["design"] == "ibex"].copy()
test_A  = df[df["design"] == "gcd"].copy()

print(f"  Train (ibex): {train_A.shape[0]:,} rows")
print(f"  Test  (gcd) : {test_A.shape[0]:,} rows")

# Class balance in each split
for label in ["y_help", "y_strong"]:
    tr_pos  = train_A[label].sum()
    tr_pct  = tr_pos / len(train_A) * 100
    te_pos  = test_A[label].sum()
    te_pct  = te_pos / len(test_A) * 100
    tr_spw  = (len(train_A) - tr_pos) / tr_pos if tr_pos > 0 else float("inf")
    print(f"\n  {label}:")
    print(f"    Train positives: {tr_pos:,} ({tr_pct:.1f}%)  "
          f"scale_pos_weight={tr_spw:.1f}")
    print(f"    Test  positives: {te_pos:,} ({te_pct:.1f}%)")

# =============================================================
# 4. CREATE EXPERIMENT B: train=gcd, test=ibex
# =============================================================
print("\n" + "=" * 60)
print("4. EXPERIMENT B: train=gcd, test=ibex")
print("=" * 60)

train_B = df[df["design"] == "gcd"].copy()
test_B  = df[df["design"] == "ibex"].copy()

print(f"  Train (gcd) : {train_B.shape[0]:,} rows")
print(f"  Test  (ibex): {test_B.shape[0]:,} rows")

for label in ["y_help", "y_strong"]:
    tr_pos  = train_B[label].sum()
    tr_pct  = tr_pos / len(train_B) * 100
    te_pos  = test_B[label].sum()
    te_pct  = te_pos / len(test_B) * 100
    tr_spw  = (len(train_B) - tr_pos) / tr_pos if tr_pos > 0 else float("inf")
    print(f"\n  {label}:")
    print(f"    Train positives: {tr_pos:,} ({tr_pct:.1f}%)  "
          f"scale_pos_weight={tr_spw:.1f}")
    print(f"    Test  positives: {te_pos:,} ({te_pct:.1f}%)")

# =============================================================
# 5. RUN_ID GROUPS - for GroupKFold CV in Step 5
# Each run_id is a group. Rows in the same run share the same
# before_tns and before_wns so they must stay together in CV.
# =============================================================
print("\n" + "=" * 60)
print("5. RUN_ID GROUPS (for GroupKFold CV)")
print("=" * 60)

for name, split in [("Experiment A train (ibex)", train_A),
                     ("Experiment B train (gcd)",  train_B)]:
    run_ids = split["run_id"].unique()
    print(f"\n  {name}:")
    print(f"    run_ids ({len(run_ids)} total): {run_ids.tolist()}")
    for rid in run_ids:
        n = (split["run_id"] == rid).sum()
        print(f"      {rid:<25} -> {n:,} rows")

# =============================================================
# 6. FEATURE MATRIX SHAPES
# =============================================================
print("\n" + "=" * 60)
print("6. FEATURE MATRIX SHAPES")
print("=" * 60)

X_train_A = train_A[feature_cols]
X_test_A  = test_A[feature_cols]
X_train_B = train_B[feature_cols]
X_test_B  = test_B[feature_cols]

print(f"  Exp A -> X_train: {X_train_A.shape}  X_test: {X_test_A.shape}")
print(f"  Exp B -> X_train: {X_train_B.shape}  X_test: {X_test_B.shape}")

# Confirm no missing values in any split
for name, X in [("X_train_A", X_train_A), ("X_test_A",  X_test_A),
                 ("X_train_B", X_train_B), ("X_test_B",  X_test_B)]:
    missing = X.isnull().sum().sum()
    status  = "CLEAN" if missing == 0 else f"WARNING: {missing} missing"
    print(f"  {name} missing values: {status}")

# =============================================================
# 7. FEATURE DISTRIBUTION SHIFT CHECK
# Compare mean of each feature between train and test
# Large differences = distribution shift = harder generalization
# =============================================================
print("\n" + "=" * 60)
print("7. DISTRIBUTION SHIFT CHECK (Experiment A)")
print("=" * 60)

# Check only numeric non-binary features for readability
numeric_features = [
    "clk_period", "before_wns", "before_tns", "before_violations",
    "cell_slack", "fanout", "area_delta", "slack_normalized",
    "tns_per_violation", "slack_to_clk", "wns_to_clk",
    "drive_from", "drive_to", "sizing_step",
    "n_loads_moved", "n_crit_loads", "is_critical"
]

print(f"\n  {'Feature':<25} {'Train(ibex) mean':>18} "
      f"{'Test(gcd) mean':>16} {'Ratio':>8}")
print("  " + "-" * 72)

for col in numeric_features:
    if col not in feature_cols:
        continue
    tr_mean = X_train_A[col].mean()
    te_mean = X_test_A[col].mean()
    ratio   = te_mean / tr_mean if tr_mean != 0 else float("inf")
    flag    = " <-- SHIFT" if abs(ratio) > 3 or abs(ratio) < 0.33 else ""
    print(f"  {col:<25} {tr_mean:>18.4f} {te_mean:>16.4f} "
          f"{ratio:>8.2f}{flag}")

# =============================================================
# 8. SAVE ALL 4 SPLITS
# =============================================================
print("\n" + "=" * 60)
print("8. SAVING SPLIT FILES")
print("=" * 60)

splits = {
    "train_A.csv": train_A,
    "test_A.csv" : test_A,
    "train_B.csv": train_B,
    "test_B.csv" : test_B,
}

for filename, data in splits.items():
    path = os.path.join(OUTPUT_DIR, filename)
    data.to_csv(path, index=False)
    print(f"  Saved: {path}  shape={data.shape}")

# =============================================================
# 9. SAVE FEATURE COLUMN LIST
# We save this so Steps 5, 6, 7 all use identical features
# =============================================================
feat_path = os.path.join(OUTPUT_DIR, "feature_cols.txt")
with open(feat_path, "w") as f:
    for col in feature_cols:
        f.write(col + "\n")
print(f"\n  Feature list saved to: {feat_path}")

# =============================================================
# 10. SPLIT SUMMARY PLOT
# =============================================================
print("\n" + "=" * 60)
print("10. SAVING SPLIT SUMMARY PLOT")
print("=" * 60)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Train/Test Split Summary", fontsize=14, fontweight="bold")

experiments = [
    ("Exp A - Train (ibex)", train_A),
    ("Exp A - Test  (gcd)",  test_A),
    ("Exp B - Train (gcd)",  train_B),
    ("Exp B - Test  (ibex)", test_B),
]

for ax, (title, data) in zip(axes.flatten(), experiments):
    labels_data = {
        "y_help\nneg"    : (data["y_help"] == 0).sum(),
        "y_help\npos"    : (data["y_help"] == 1).sum(),
        "y_strong\nneg"  : (data["y_strong"] == 0).sum(),
        "y_strong\npos"  : (data["y_strong"] == 1).sum(),
    }
    colors = ["steelblue", "orange", "steelblue", "red"]
    bars = ax.bar(labels_data.keys(), labels_data.values(),
                  color=colors, edgecolor="white", alpha=0.85)
    ax.set_title(f"{title}\n(n={len(data):,})", fontsize=10)
    ax.set_ylabel("Count")
    for bar, val in zip(bars, labels_data.values()):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 10,
                str(val), ha="center", va="bottom", fontsize=8)

plt.tight_layout()
plot_path = os.path.join(PLOTS_DIR, "04_split_summary.png")
plt.savefig(plot_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"  Plot saved to: {plot_path}")

print("\n" + "=" * 60)
print("Step 4 COMPLETE. Paste the output and we move to Step 5.")
print("=" * 60)
