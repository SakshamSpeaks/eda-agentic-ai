"""
Add normalised features to all_runs.csv.
Normalisation removes scale differences between gcd and ibex.
"""
import pandas as pd
from pathlib import Path

DATA = Path.home() / "eda_agentic_ai" / "data"

df = pd.read_csv(DATA / "all_runs.csv")
df["clock_period_ns"]  = pd.to_numeric(df["clock_period_ns"],  errors='coerce')
df["core_utilization"] = pd.to_numeric(df["core_utilization"], errors='coerce')

# timing features normalised by clock period
# this makes gcd and ibex comparable
# a violation of 0.1ns on a 0.35ns clock is worse than
# a violation of 0.1ns on a 2.2ns clock
clk = df["clock_period_ns"]
df["fp_wns_norm"]     = df["fp_wns"]     / clk
df["fp_tns_norm"]     = df["fp_tns"]     / clk
df["gp_wns_norm"]     = df["gp_wns"]     / clk
df["gp_tns_norm"]     = df["gp_tns"]     / clk
df["resize_wns_norm"] = df["resize_wns"] / clk
df["resize_tns_norm"] = df["resize_tns"] / clk
df["cts_wns_norm"]    = df["cts_wns"]    / clk
df["cts_tns_norm"]    = df["cts_tns"]    / clk
df["grt_wns_norm"]    = df["grt_wns"]    / clk
df["grt_tns_norm"]    = df["grt_tns"]    / clk
df["wns_norm"]        = df["wns"]        / clk
df["tns_norm"]        = df["tns"]        / clk

# wirelength and area normalised by cell count
# this removes the size difference between gcd and ibex
cells = df["synth_cell_count"]
df["wirelength_per_cell"] = df["grt_wirelength"]    / cells
df["area_per_cell"]       = df["instance_area_um2"] / cells
df["route_wl_per_cell"]   = df["route_wirelength"]  / cells

# violations normalised by cell count
df["violations_per_cell"] = df["setup_violations"]  / cells

# power normalised by cell count
df["power_per_cell"] = df["power_total_w"] / cells

# cts buffers as fraction of total cells
df["cts_buffer_ratio"] = df["cts_buffers"] / df["cts_cell_count"]

# utilization change from placement to final
df["util_delta"] = df["final_utilization"] - df["fp_utilization"]

# save
df.to_csv(DATA / "all_runs_norm.csv", index=False)

print("Added normalised features")
print(f"Original columns : 59")
print(f"New columns      : {len(df.columns)}")
print(f"Rows             : {len(df)}")

print("\nSample normalised WNS values:")
print(df[["design", "run", "clock_period_ns",
          "wns", "wns_norm"]].to_string(index=False))
