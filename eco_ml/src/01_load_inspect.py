# =============================================================
# Phase 4 - Step 1: Load and Inspect
# =============================================================
# This script does ONE thing: understand the raw data before
# touching it. Never skip this step in any ML project.
# =============================================================

import pandas as pd
import numpy as np
import os

# =============================================================
# CONFIG - change this path if your CSV is somewhere else
# =============================================================
DATA_PATH = "/home/ysaksham/eda_agentic_ai/eco_ml/data/eco_dataset_all.csv"
OUTPUT_DIR = "/home/ysaksham/eda_agentic_ai/eco_ml/outputs/results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# =============================================================
# 1. LOAD
# =============================================================
print("=" * 60)
print("1. LOADING DATA")
print("=" * 60)
df = pd.read_csv(DATA_PATH)
print(f"Shape: {df.shape}")
print(f"Rows: {df.shape[0]:,}  |  Columns: {df.shape[1]}")

# =============================================================
# 2. COLUMN OVERVIEW
# =============================================================
print("\n" + "=" * 60)
print("2. COLUMN TYPES")
print("=" * 60)
print(df.dtypes.to_string())

# =============================================================
# 3. MISSING VALUES
# =============================================================
print("\n" + "=" * 60)
print("3. MISSING VALUES")
print("=" * 60)
missing = df.isnull().sum()
missing_pct = (missing / len(df) * 100).round(2)
missing_df = pd.DataFrame({
    "missing_count": missing,
    "missing_pct": missing_pct
}).query("missing_count > 0")
print(missing_df.to_string())

# =============================================================
# 4. PER DESIGN BREAKDOWN
# =============================================================
print("\n" + "=" * 60)
print("4. PER DESIGN BREAKDOWN")
print("=" * 60)
for design in df["design"].unique():
    sub = df[df["design"] == design]
    print(f"\n  Design: {design.upper()}")
    print(f"    Rows            : {len(sub):,}")
    print(f"    before_tns min  : {sub['before_tns'].min():.4f} ns")
    print(f"    before_tns max  : {sub['before_tns'].max():.4f} ns")
    print(f"    before_wns min  : {sub['before_wns'].min():.4f} ns")
    print(f"    before_wns max  : {sub['before_wns'].max():.4f} ns")
    print(f"    clk_period vals : {sorted(sub['clk_period'].unique())}")
    print(f"    action_types    : {sub['action_type'].unique().tolist()}")
    print(f"    run_ids         : {sub['run_id'].unique().tolist()}")

# =============================================================
# 5. CLASS BALANCE PREVIEW
# =============================================================
print("\n" + "=" * 60)
print("5. CLASS BALANCE PREVIEW (improvement_tns thresholds)")
print("=" * 60)

for design in df["design"].unique():
    sub = df[df["design"] == design]
    print(f"\n  Design: {design.upper()}  (n={len(sub):,})")

    for threshold, label in [(0.001, "y_help  (>=1ps)"),
                              (0.010, "y_strong(>=10ps)")]:
        positive = (sub["improvement_tns"] >= threshold).sum()
        pct = positive / len(sub) * 100
        print(f"    {label} -> positives: {positive:,}  ({pct:.1f}%)")

# =============================================================
# 6. STRUCTURAL MISSINGNESS CHECK
# =============================================================
print("\n" + "=" * 60)
print("6. STRUCTURAL MISSINGNESS (n_loads_moved vs action_type)")
print("=" * 60)
cross = df.groupby("action_type")["n_loads_moved"].apply(
    lambda x: f"missing={x.isnull().sum()}  present={x.notnull().sum()}"
)
print(cross.to_string())

# =============================================================
# 7. TARGET COLUMN DISTRIBUTION
# =============================================================
print("\n" + "=" * 60)
print("7. improvement_tns DISTRIBUTION")
print("=" * 60)
print(df["improvement_tns"].describe().round(6).to_string())
print(f"\n  Zero exactly       : {(df['improvement_tns'] == 0).sum():,}")
print(f"  Negative (harmful) : {(df['improvement_tns'] < 0).sum():,}")
print(f"  >= 0.001 (help)    : {(df['improvement_tns'] >= 0.001).sum():,}")
print(f"  >= 0.010 (strong)  : {(df['improvement_tns'] >= 0.010).sum():,}")

# =============================================================
# 8. LEAKAGE COLUMNS CONFIRMATION
# =============================================================
print("\n" + "=" * 60)
print("8. POST-ECO (LEAKAGE) COLUMNS TO DROP LATER")
print("=" * 60)
leakage_cols = [
    "after_wns", "after_tns", "after_violations",
    "improvement_wns", "improved_wns", "improved_tns",
    "improved", "action_cell"
]
for col in leakage_cols:
    print(f"  DROP -> {col}")

print("\n  improvement_tns -> TARGET ONLY (not a feature)")

# =============================================================
# 9. SAVE SUMMARY
# =============================================================
summary_path = os.path.join(OUTPUT_DIR, "01_inspection_summary.txt")
with open(summary_path, "w") as f:
    f.write(f"Shape: {df.shape}\n")
    f.write(f"Designs: {df['design'].unique().tolist()}\n")
    f.write(f"Run IDs: {df['run_id'].unique().tolist()}\n")
    f.write(f"Missing:\n{missing_df.to_string()}\n")
print(f"\nSummary saved to: {summary_path}")

print("\n" + "=" * 60)
print("Step 1 COMPLETE. Paste the output above and we move to Step 2.")
print("=" * 60)
