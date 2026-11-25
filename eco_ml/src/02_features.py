# =============================================================
# Phase 4 - Step 2: Feature Engineering
# =============================================================
# This script takes the raw CSV and produces a clean feature
# matrix ready for ML. No labels yet, just features.
# Rule: ONLY use information available BEFORE the ECO runs.
# =============================================================

import pandas as pd
import numpy as np
import os
import re

# =============================================================
# CONFIG
# =============================================================
DATA_PATH   = "/home/ysaksham/eda_agentic_ai/eco_ml/data/eco_dataset_all.csv"
OUTPUT_DIR  = "/home/ysaksham/eda_agentic_ai/eco_ml/outputs/results"
OUTPUT_FILE = "/home/ysaksham/eda_agentic_ai/eco_ml/data/eco_features.csv"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# =============================================================
# 1. LOAD RAW DATA
# =============================================================
print("=" * 60)
print("1. LOADING RAW DATA")
print("=" * 60)
df = pd.read_csv(DATA_PATH)
print(f"Raw shape: {df.shape}")

# =============================================================
# 2. DROP POST-ECO LEAKAGE COLUMNS
# Keep improvement_tns separately as target before dropping
# =============================================================
print("\n" + "=" * 60)
print("2. SEPARATING TARGET AND DROPPING LEAKAGE COLUMNS")
print("=" * 60)

# Save target and keys before dropping
target         = df["improvement_tns"].copy()
design_col     = df["design"].copy()
run_id_col     = df["run_id"].copy()

# These columns are computed AFTER the ECO runs -> leakage
leakage_cols = [
    "after_wns",
    "after_tns",
    "after_violations",
    "improvement_wns",
    "improved_wns",
    "improved_tns",
    "improved",
    "improvement_tns",   # target - not a feature
    "action_cell",       # instance name - not generalizable
]

df_clean = df.drop(columns=leakage_cols)
print(f"Columns after dropping leakage: {df_clean.shape[1]}")
print(f"Remaining columns: {df_clean.columns.tolist()}")

# =============================================================
# 3. EXTRACT drive_to FROM action_to STRING
# action_to looks like "NAND2_X2", "INV_X4" etc.
# We extract the number after X as the target drive strength
# =============================================================
print("\n" + "=" * 60)
print("3. EXTRACTING drive_to FROM action_to")
print("=" * 60)

def extract_drive_strength(cell_string):
    """
    Extracts drive strength number from strings like NAND2_X2 -> 2
    Returns NaN if pattern not found
    """
    match = re.search(r'_X(\d+)', str(cell_string))
    if match:
        return int(match.group(1))
    return np.nan

df_clean["drive_to"] = df_clean["action_to"].apply(extract_drive_strength)

# Verify extraction
print(f"Sample action_to -> drive_to mapping:")
sample = df_clean[["action_to", "drive_to"]].drop_duplicates().sort_values("action_to")
print(sample.to_string(index=False))

# =============================================================
# 4. ENGINEER sizing_step
# How big a jump: X1->X2 is step 1, X1->X4 is step 3
# A bigger jump means a stronger intervention
# =============================================================
print("\n" + "=" * 60)
print("4. ENGINEERING sizing_step (drive_to - drive_from)")
print("=" * 60)

df_clean["sizing_step"] = df_clean["drive_to"] - df_clean["drive_from"]

print("sizing_step distribution:")
print(df_clean["sizing_step"].value_counts().sort_index().to_string())

# =============================================================
# 5. NORMALIZE cell_slack BY abs(before_tns)
# A slack of -0.1 ns means very different things on a design
# with TNS=-4 ns vs TNS=-236 ns
# =============================================================
print("\n" + "=" * 60)
print("5. NORMALIZING cell_slack BY abs(before_tns)")
print("=" * 60)

df_clean["slack_normalized"] = (
    df_clean["cell_slack"] / df_clean["before_tns"].abs()
)

print("slack_normalized stats:")
print(df_clean["slack_normalized"].describe().round(6).to_string())

# =============================================================
# 6. TIMING PRESSURE FEATURES
# These capture how close the design is to its timing budget
# =============================================================
print("\n" + "=" * 60)
print("6. ENGINEERING TIMING PRESSURE FEATURES")
print("=" * 60)

# TNS per violation: how bad is each violation on average
df_clean["tns_per_violation"] = (
    df_clean["before_tns"] / df_clean["before_violations"]
)

# Slack as fraction of clock period: normalized criticality
df_clean["slack_to_clk"] = (
    df_clean["cell_slack"] / df_clean["clk_period"]
)

# WNS as fraction of clock period
df_clean["wns_to_clk"] = (
    df_clean["before_wns"] / df_clean["clk_period"]
)

# Is this gate critical? slack within 20% of WNS
df_clean["is_critical"] = (
    df_clean["cell_slack"] <= df_clean["before_wns"] * 0.8
).astype(int)

print("is_critical distribution:")
print(df_clean["is_critical"].value_counts().to_string())
print("\ntns_per_violation stats:")
print(df_clean["tns_per_violation"].describe().round(6).to_string())

# =============================================================
# 7. HANDLE STRUCTURAL MISSINGNESS
# n_loads_moved and n_crit_loads are ONLY present for
# buffer actions. For resize rows they are structurally NaN.
# Fill with -1 (sentinel) and add an indicator flag.
# =============================================================
print("\n" + "=" * 60)
print("7. HANDLING STRUCTURAL MISSINGNESS")
print("=" * 60)

# Add indicator flag BEFORE filling
df_clean["has_load_info"] = df_clean["n_loads_moved"].notnull().astype(int)

# Fill with -1 sentinel (not 0, because 0 loads moved is a real value)
df_clean["n_loads_moved"] = df_clean["n_loads_moved"].fillna(-1)
df_clean["n_crit_loads"]  = df_clean["n_crit_loads"].fillna(-1)

print("has_load_info distribution:")
print(df_clean["has_load_info"].value_counts().to_string())
print("\nn_loads_moved after fill (sample):")
print(df_clean["n_loads_moved"].value_counts().head(10).to_string())

# =============================================================
# 8. FILL REMAINING MISSING VALUES
# cell_slack has 17 missing values
# Fill with the design-level median (safer than global median)
# =============================================================
print("\n" + "=" * 60)
print("8. FILLING REMAINING MISSING VALUES (cell_slack)")
print("=" * 60)

before = df_clean["cell_slack"].isnull().sum()
df_clean["cell_slack"] = df_clean.groupby("design")["cell_slack"].transform(
    lambda x: x.fillna(x.median())
)
after = df_clean["cell_slack"].isnull().sum()
print(f"cell_slack missing: before={before}, after={after}")

# ---- ADD THESE 4 LINES ----
# Recompute derived features now that cell_slack has no missing values
df_clean["slack_normalized"] = df_clean["cell_slack"] / df_clean["before_tns"].abs()
df_clean["slack_to_clk"]     = df_clean["cell_slack"] / df_clean["clk_period"]
print("Recomputed slack_normalized and slack_to_clk after filling cell_slack")
# ---------------------------

# =============================================================
# 9. ONE-HOT ENCODE CATEGORICAL COLUMNS
# cell_type  : NAND2, INV, NOR2 etc
# action_type: resize, buffer_noncrit, buffer_all
# drop_first=False so we keep all categories explicitly
# =============================================================
print("\n" + "=" * 60)
print("9. ONE-HOT ENCODING CATEGORICAL COLUMNS")
print("=" * 60)

cols_to_encode = ["cell_type", "action_type"]

for col in cols_to_encode:
    print(f"\n  Encoding {col}: {df_clean[col].unique().tolist()}")

df_clean = pd.get_dummies(
    df_clean,
    columns=cols_to_encode,
    drop_first=False,
    dtype=int
)

# Drop action_from and action_to after extracting drive_to
# They are raw strings not useful after extraction
df_clean = df_clean.drop(columns=["action_from", "action_to"])

print(f"\nShape after encoding: {df_clean.shape}")
print(f"New columns added:")
new_cols = [c for c in df_clean.columns if c.startswith("cell_type_") 
            or c.startswith("action_type_")]
for c in new_cols:
    print(f"  {c}")

# =============================================================
# 10. ATTACH TARGET AND KEYS BACK
# Keep design and run_id for splitting and grouping in CV
# =============================================================
print("\n" + "=" * 60)
print("10. ATTACHING TARGET AND KEYS")
print("=" * 60)

df_clean["improvement_tns"] = target.values
df_clean["design"]          = design_col.values
df_clean["run_id"]          = run_id_col.values

# =============================================================
# 11. FINAL FEATURE SUMMARY
# =============================================================
print("\n" + "=" * 60)
print("11. FINAL FEATURE SUMMARY")
print("=" * 60)

# Columns that are features (not keys or target)
non_feature_cols = ["improvement_tns", "design", "run_id"]
feature_cols = [c for c in df_clean.columns if c not in non_feature_cols]

print(f"\nTotal features : {len(feature_cols)}")
print(f"Feature columns:")
for i, col in enumerate(feature_cols, 1):
    dtype = df_clean[col].dtype
    missing = df_clean[col].isnull().sum()
    print(f"  {i:2d}. {col:<30} dtype={dtype}  missing={missing}")

# Check no missing values remain in features
total_missing = df_clean[feature_cols].isnull().sum().sum()
print(f"\nTotal missing values in feature matrix: {total_missing}")
if total_missing == 0:
    print("CLEAN - no missing values remain")
else:
    print("WARNING - missing values still present, check above")

# =============================================================
# 12. SAVE
# =============================================================
print("\n" + "=" * 60)
print("12. SAVING eco_features.csv")
print("=" * 60)

df_clean.to_csv(OUTPUT_FILE, index=False)
print(f"Saved to : {OUTPUT_FILE}")
print(f"Shape    : {df_clean.shape}")

print("\n" + "=" * 60)
print("Step 2 COMPLETE. Paste the output and we move to Step 3.")
print("=" * 60)
