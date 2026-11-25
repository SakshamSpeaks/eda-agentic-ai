# =============================================================
# Phase 4 - Step 3: Label Creation
# =============================================================
# This script creates binary labels from improvement_tns.
# We frame the problem as: "will this ECO action help?"
# Two labels with different thresholds give us two difficulty
# levels to train and evaluate on.
# =============================================================

import pandas as pd
import numpy as np
import os
import matplotlib
matplotlib.use("Agg")  # no display needed, saves to file
import matplotlib.pyplot as plt

# =============================================================
# CONFIG
# =============================================================
DATA_PATH   = "/home/ysaksham/eda_agentic_ai/eco_ml/data/eco_features.csv"
OUTPUT_FILE = "/home/ysaksham/eda_agentic_ai/eco_ml/data/eco_labeled.csv"
PLOTS_DIR   = "/home/ysaksham/eda_agentic_ai/eco_ml/outputs/plots"
os.makedirs(PLOTS_DIR, exist_ok=True)

# Thresholds in nanoseconds
THRESHOLD_HELP   = 0.001   # 1  ps -> any meaningful improvement
THRESHOLD_STRONG = 0.010   # 10 ps -> strong improvement

# =============================================================
# 1. LOAD FEATURE FILE
# =============================================================
print("=" * 60)
print("1. LOADING FEATURE FILE")
print("=" * 60)
df = pd.read_csv(DATA_PATH)
print(f"Shape: {df.shape}")
print(f"Designs: {df['design'].unique().tolist()}")

# =============================================================
# 2. CONFIRM TARGET COLUMN IS PRESENT
# =============================================================
print("\n" + "=" * 60)
print("2. TARGET COLUMN CHECK")
print("=" * 60)
print(f"improvement_tns present: {'improvement_tns' in df.columns}")
print(f"improvement_tns stats:")
print(df["improvement_tns"].describe().round(6).to_string())

# =============================================================
# 3. CREATE BINARY LABELS
# =============================================================
print("\n" + "=" * 60)
print("3. CREATING BINARY LABELS")
print("=" * 60)

# y_help: 1 if the action improved TNS by at least 1 ps
df["y_help"] = (df["improvement_tns"] >= THRESHOLD_HELP).astype(int)

# y_strong: 1 if the action improved TNS by at least 10 ps
df["y_strong"] = (df["improvement_tns"] >= THRESHOLD_STRONG).astype(int)

print(f"\nThresholds used:")
print(f"  y_help   : improvement_tns >= {THRESHOLD_HELP} ns  (1  ps)")
print(f"  y_strong : improvement_tns >= {THRESHOLD_STRONG} ns  (10 ps)")

# =============================================================
# 4. CLASS BALANCE - OVERALL
# =============================================================
print("\n" + "=" * 60)
print("4. CLASS BALANCE - OVERALL")
print("=" * 60)

for label in ["y_help", "y_strong"]:
    pos  = df[label].sum()
    neg  = len(df) - pos
    pct  = pos / len(df) * 100
    ratio = neg / pos if pos > 0 else float("inf")
    print(f"\n  {label}:")
    print(f"    Positive (1) : {pos:,}   ({pct:.1f}%)")
    print(f"    Negative (0) : {neg:,}   ({100-pct:.1f}%)")
    print(f"    Neg:Pos ratio: {ratio:.1f}:1  "
          f"-> scale_pos_weight = {ratio:.1f}")

# =============================================================
# 5. CLASS BALANCE - PER DESIGN
# =============================================================
print("\n" + "=" * 60)
print("5. CLASS BALANCE - PER DESIGN")
print("=" * 60)

for design in df["design"].unique():
    sub = df[df["design"] == design]
    print(f"\n  Design: {design.upper()}  (n={len(sub):,})")
    for label in ["y_help", "y_strong"]:
        pos = sub[label].sum()
        pct = pos / len(sub) * 100
        neg = len(sub) - pos
        ratio = neg / pos if pos > 0 else float("inf")
        print(f"    {label}: pos={pos:,} ({pct:.1f}%)  "
              f"neg={neg:,}  ratio={ratio:.1f}:1")

# =============================================================
# 6. CLASS BALANCE - PER ACTION TYPE
# This tells us which actions are most likely to help
# =============================================================
# =============================================================
# 6. CLASS BALANCE - PER ACTION TYPE
# action_type was one-hot encoded in Step 2
# so we reconstruct it from the dummy columns
# =============================================================
print("\n" + "=" * 60)
print("6. CLASS BALANCE - PER ACTION TYPE")
print("=" * 60)

# Reconstruct action_type from one-hot columns
action_type_cols = {
    "resize"        : "action_type_resize",
    "buffer_noncrit": "action_type_buffer_noncrit",
    "buffer_all"    : "action_type_buffer_all"
}

for action, col in action_type_cols.items():
    if col not in df.columns:
        print(f"  WARNING: {col} not found, skipping")
        continue
    sub = df[df[col] == 1]
    print(f"\n  action_type: {action}  (n={len(sub):,})")
    for label in ["y_help", "y_strong"]:
        pos = sub[label].sum()
        pct = pos / len(sub) * 100 if len(sub) > 0 else 0
        print(f"    {label}: pos={pos:,} ({pct:.1f}%)")
# =============================================================
# 7. LABEL OVERLAP CHECK
# Every y_strong=1 must also be y_help=1
# If not, our thresholds are inconsistent
# =============================================================
print("\n" + "=" * 60)
print("7. LABEL CONSISTENCY CHECK")
print("=" * 60)

# y_strong=1 but y_help=0 would be a contradiction
inconsistent = df[(df["y_strong"] == 1) & (df["y_help"] == 0)]
print(f"  Rows where y_strong=1 but y_help=0: {len(inconsistent)}")
if len(inconsistent) == 0:
    print("  CONSISTENT - every strong improvement is also a help")
else:
    print("  WARNING - inconsistency detected, check thresholds")

# y_help positives that are NOT y_strong (moderate improvements)
moderate = df[(df["y_help"] == 1) & (df["y_strong"] == 0)]
print(f"  Moderate improvements (y_help=1, y_strong=0): {len(moderate):,}")
print(f"  Strong improvements   (y_strong=1)           : {df['y_strong'].sum():,}")

# =============================================================
# 8. IMPROVEMENT_TNS DISTRIBUTION PLOT
# Visualize where our thresholds sit
# =============================================================
print("\n" + "=" * 60)
print("8. SAVING DISTRIBUTION PLOT")
print("=" * 60)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("improvement_tns Distribution with Label Thresholds",
             fontsize=13, fontweight="bold")

for ax, design in zip(axes, ["gcd", "ibex"]):
    sub = df[df["design"] == design]["improvement_tns"]

    # Clip for visibility: most values cluster near 0
    clipped = sub.clip(-0.1, 0.1)

    ax.hist(clipped, bins=80, color="steelblue",
            edgecolor="white", alpha=0.8)

    ax.axvline(THRESHOLD_HELP,   color="orange",
               linewidth=2, linestyle="--",
               label=f"y_help  threshold ({THRESHOLD_HELP} ns)")
    ax.axvline(THRESHOLD_STRONG, color="red",
               linewidth=2, linestyle="--",
               label=f"y_strong threshold ({THRESHOLD_STRONG} ns)")
    ax.axvline(0, color="gray", linewidth=1, linestyle=":")

    ax.set_title(f"Design: {design.upper()}", fontsize=11)
    ax.set_xlabel("improvement_tns (ns) [clipped to -0.1, 0.1]")
    ax.set_ylabel("Count")
    ax.legend(fontsize=8)

plt.tight_layout()
plot_path = os.path.join(PLOTS_DIR, "03_label_distribution.png")
plt.savefig(plot_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"  Plot saved to: {plot_path}")

# =============================================================
# 9. FINAL LABEL SUMMARY TABLE
# =============================================================
print("\n" + "=" * 60)
print("9. FINAL LABEL SUMMARY TABLE")
print("=" * 60)

rows = []
for design in ["gcd", "ibex", "all"]:
    sub = df if design == "all" else df[df["design"] == design]
    for label in ["y_help", "y_strong"]:
        pos   = sub[label].sum()
        total = len(sub)
        rows.append({
            "design"   : design,
            "label"    : label,
            "positive" : pos,
            "negative" : total - pos,
            "total"    : total,
            "pos_pct"  : round(pos / total * 100, 2),
            "spw"      : round((total - pos) / pos, 1) if pos > 0 else "inf"
        })

summary_df = pd.DataFrame(rows)
print(summary_df.to_string(index=False))

# =============================================================
# 10. DROP TARGET COLUMN AND SAVE
# Keep improvement_tns in the file for reference
# but the labels y_help and y_strong are what we train on
# =============================================================
print("\n" + "=" * 60)
print("10. SAVING eco_labeled.csv")
print("=" * 60)

df.to_csv(OUTPUT_FILE, index=False)
print(f"Saved to : {OUTPUT_FILE}")
print(f"Shape    : {df.shape}")
print(f"Columns  : {df.columns.tolist()}")

print("\n" + "=" * 60)
print("Step 3 COMPLETE. Paste the output and we move to Step 4.")
print("=" * 60)
