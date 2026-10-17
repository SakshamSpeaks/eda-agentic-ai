"""
Parameter sweep for ibex on nangate45.

ibex facts:
  - DESIGN_NICKNAME : ibex  (folder name, used in paths)
  - DESIGN_NAME     : ibex_core (actual RTL top module)
  - Natural fmax    : ~2.2ns (454 MHz)
  - Default util    : 50%
  - Source          : SystemVerilog, uses slang frontend

Sweep grid:
  - 5 utilizations x 4 clock periods = 20 runs
  - Each run takes 15-30 minutes
  - Total estimated time: 5-10 hours (run on college server)
"""

import os
import re
import subprocess
import shutil
import time
import sys
from pathlib import Path

# make sure parse_run is importable from anywhere
sys.path.insert(0, str(Path.home() / "eda_agentic_ai" / "scripts"))
from parse_run import parse_run, append_to_csv

# ── paths ──────────────────────────────────────────────────────────────
ORFS_FLOW  = Path(os.path.expanduser("~/OpenROAD-flow-scripts/flow"))
DESIGN     = "ibex"          # folder name under designs/nangate45/
PLATFORM   = "nangate45"
OUTPUT_CSV = Path(os.path.expanduser(
    "~/eda_agentic_ai/data/ibex_runs.csv"))
ORIG_CFG   = ORFS_FLOW / "designs" / PLATFORM / DESIGN / "config.mk"
ORIG_SDC   = ORFS_FLOW / "designs" / PLATFORM / DESIGN / "constraint.sdc"

# ── sweep grid ─────────────────────────────────────────────────────────
# Natural fmax is 2.2ns. Grid covers tight to easy:
#   1.5ns = very tight (0.68x natural) → many violations expected
#   1.8ns = tight     (0.82x natural) → moderate violations
#   2.2ns = natural   (1.0x)          → marginal
#   2.8ns = easy      (1.27x natural) → few or no violations
#
# Utilization range 30-70%.
# Lower than gcd because ibex is much larger and
# high util + tight clock causes placement failure.

UTILIZATIONS  = [30, 40, 50, 60, 70]
CLOCK_PERIODS = [1.5, 1.8, 2.2, 2.8]

# ── errors that mean data is intact but make returned non-zero ──────────
HARMLESS_ERRORS = ["STA-2204", "GUI-0070"]

# ── real errors that mean the run truly failed ──────────────────────────
REAL_ERRORS = [
    "FLW-0024",          # place density exceeded 1.0
    "DPL-0036",          # detailed placement failed
    "Error: global_place",
    "cannot be placed",
]


def write_config(util):
    """Set CORE_UTILIZATION and zero PLACE_DENSITY_LB_ADDON."""
    content = ORIG_CFG.read_text()
    content = re.sub(
        r'(export\s+CORE_UTILIZATION\s*\??=\s*)\S+',
        f'\\g<1>{util}',
        content
    )
    content = re.sub(
        r'(export\s+PLACE_DENSITY_LB_ADDON\s*=\s*)\S+',
        r'\g<1>0.0',
        content
    )
    ORIG_CFG.write_text(content)


def write_sdc(period_ns):
    """Set clock period in constraint.sdc."""
    content = ORIG_SDC.read_text()
    content = re.sub(
        r'(set\s+clk_period\s+)[\d.]+',
        f'\\g<1>{period_ns}',
        content
    )
    ORIG_SDC.write_text(content)


def clean_run():
    """Delete all previous results for a clean run."""
    for sub in ["results", "logs", "reports"]:
        d = ORFS_FLOW / sub / PLATFORM / DESIGN / "base"
        if d.exists():
            shutil.rmtree(d)
            print(f"  Cleaned {sub}/")


def is_harmless_failure():
    """
    Return True if make failed only due to WSL screenshot errors.
    We check two things:
    1. 6_report.json exists (all real data was written before crash)
    2. The error is only the known GUI/STA screenshot issue
    """
    json_path = (ORFS_FLOW / "logs" / PLATFORM / DESIGN
                 / "base" / "6_report.json")
    if not json_path.exists():
        print("  6_report.json missing - real failure")
        return False

    log_path = (ORFS_FLOW / "logs" / PLATFORM / DESIGN
                / "base" / "6_report.log")
    if log_path.exists():
        text = log_path.read_text()
        has_harmless = any(e in text for e in HARMLESS_ERRORS)
        has_real     = any(e in text for e in REAL_ERRORS)
        if has_real:
            print("  Real error found in log - not a harmless failure")
            return False
        if has_harmless:
            print("  Only screenshot errors found - data is intact")
            return True

    # if log is missing but json exists, assume harmless
    return True


def run_flow():
    """
    Run make for ibex.
    Returns (success, harmless_fail).
    success=True      → make returned 0, everything clean
    harmless_fail=True → make failed but only screenshot errors,
                         6_report.json is intact
    """
    env = os.environ.copy()
    env["OPENROAD_EXE"]    = shutil.which("openroad") or ""
    env["YOSYS_EXE"]       = shutil.which("yosys")    or ""
    env["QT_QPA_PLATFORM"] = "offscreen"

    if not env["OPENROAD_EXE"]:
        print("  ERROR: openroad not found in PATH")
        return False, False
    if not env["YOSYS_EXE"]:
        print("  ERROR: yosys not found in PATH")
        return False, False

    result = subprocess.run(
        ["make",
         f"DESIGN_CONFIG=./designs/{PLATFORM}/{DESIGN}/config.mk"],
        cwd=str(ORFS_FLOW),
        env=env,
        timeout=3600,    # 60 minute timeout per run
    )

    if result.returncode == 0:
        return True, False

    return False, is_harmless_failure()


def verify_config():
    """Print current settings so we can confirm they changed."""
    print("  Settings written:")
    for line in ORIG_CFG.read_text().splitlines():
        if any(k in line for k in
               ["CORE_UTILIZATION", "PLACE_DENSITY_LB_ADDON"]):
            print(f"    {line.strip()}")
    for line in ORIG_SDC.read_text().splitlines():
        if line.strip().startswith("set clk_period"):
            print(f"    {line.strip()}")
            break


def print_summary(rows_saved, rows_skipped, total, output_csv):
    """Print a summary table of saved results."""
    if not output_csv.exists():
        print("  No CSV found")
        return
    import csv
    with open(output_csv) as f:
        rows = list(csv.DictReader(f))
    print(f"\n{'='*65}")
    print(f"SWEEP SUMMARY: {rows_saved}/{total} runs saved")
    print(f"{'='*65}")
    print(f"{'run':<25} {'util':>5} {'clk':>5} "
          f"{'wns':>8} {'viol':>6} {'power':>10}")
    print("-" * 65)
    for r in rows:
        print(f"{r['run']:<25} "
              f"{str(r['core_utilization']):>5} "
              f"{str(r['clock_period_ns']):>5} "
              f"{float(r['wns']):>8.3f} "
              f"{str(r['setup_violations']):>6} "
              f"{float(r['power_total_w']):>10.6f}")


def main():
    # ── backup originals ───────────────────────────────────────────────
    cfg_bak = ORIG_CFG.with_suffix(".mk.bak")
    sdc_bak = ORIG_SDC.with_suffix(".sdc.bak")
    shutil.copy(ORIG_CFG, cfg_bak)
    shutil.copy(ORIG_SDC, sdc_bak)
    print(f"Backed up config.mk      -> {cfg_bak.name}")
    print(f"Backed up constraint.sdc -> {sdc_bak.name}")

    total   = len(UTILIZATIONS) * len(CLOCK_PERIODS)
    saved   = 0
    skipped = 0

    print(f"\nIbex sweep on nangate45")
    print(f"Utilizations : {UTILIZATIONS}")
    print(f"Clock periods: {CLOCK_PERIODS} ns")
    print(f"Total runs   : {total}")
    print(f"Timeout/run  : 60 minutes")
    print(f"Output CSV   : {OUTPUT_CSV}")
    print(f"\nNatural fmax is ~2.2ns (454 MHz)")
    print(f"Runs at 1.5ns will be very tight")
    print(f"Runs at 2.8ns should be clean")

    try:
        for util in UTILIZATIONS:
            for period in CLOCK_PERIODS:
                run_name = (f"ibex_util{util}_"
                            f"clk{str(period).replace('.','p')}")
                run_num  = saved + skipped + 1

                print(f"\n{'='*60}")
                print(f"Run {run_num}/{total}: "
                      f"util={util}%  "
                      f"clock={period}ns  "
                      f"({run_name})")
                print(f"{'='*60}")

                # write settings
                write_config(util)
                write_sdc(period)
                verify_config()

                # clean previous results
                clean_run()

                # run the flow
                t0 = time.time()
                success, harmless = run_flow()
                elapsed = time.time() - t0
                mins    = int(elapsed // 60)
                secs    = int(elapsed % 60)

                if success:
                    print(f"  Completed cleanly in {mins}m {secs}s")
                elif harmless:
                    print(f"  Completed in {mins}m {secs}s "
                          f"(screenshot error only, data intact)")
                else:
                    print(f"  FAILED after {mins}m {secs}s -- skipping")
                    skipped += 1
                    continue

                # parse and save
                row = parse_run(
                    str(ORFS_FLOW),
                    design=DESIGN,
                    platform=PLATFORM,
                    run_name="base"
                )

                if row:
                    row["run"] = run_name
                    append_to_csv(row, str(OUTPUT_CSV))
                    print(f"  Saved row {saved + 1}: "
                          f"wns={row['wns']}  "
                          f"tns={row['tns']}  "
                          f"violations={row['setup_violations']}")
                    saved += 1
                else:
                    print("  Parser found no data -- skipping")
                    skipped += 1

    except KeyboardInterrupt:
        print(f"\nSweep interrupted by user after {saved} runs")

    finally:
        # always restore originals
        shutil.copy(cfg_bak, ORIG_CFG)
        shutil.copy(sdc_bak, ORIG_SDC)
        print(f"\nRestored original config.mk and constraint.sdc")
        print_summary(saved, skipped, total, OUTPUT_CSV)

if __name__ == "__main__":
    main()
