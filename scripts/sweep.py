import os
import re
import subprocess
import shutil
import time
from pathlib import Path
from parse_run import parse_run, append_to_csv

ORFS_FLOW  = Path(os.path.expanduser("~/OpenROAD-flow-scripts/flow"))
DESIGN     = "gcd"
PLATFORM   = "nangate45"
OUTPUT_CSV = Path(os.path.expanduser("~/eda_agentic_ai/data/runs.csv"))
ORIG_CFG   = ORFS_FLOW / "designs" / PLATFORM / DESIGN / "config.mk"
ORIG_SDC   = ORFS_FLOW / "designs" / PLATFORM / DESIGN / "constraint.sdc"

UTILIZATIONS  = [40, 50, 55, 60, 70]
CLOCK_PERIODS = [0.35, 0.44, 0.50, 0.60]

# known harmless errors: flow data is complete but make returns non-zero
HARMLESS_ERRORS = [
    "STA-2204",   # screenshot error in headless WSL, data already written
    "GUI-0070",   # same screenshot issue
]

def write_config(util):
    with open(ORIG_CFG) as f:
        content = f.read()
    content = re.sub(
        r'(export\s+CORE_UTILIZATION\s*\??=\s*)\S+',
        f'\\g<1>{util}', content
    )
    content = re.sub(
        r'(export\s+PLACE_DENSITY_LB_ADDON\s*=\s*)\S+',
        r'\g<1>0.0', content
    )
    with open(ORIG_CFG, "w") as f:
        f.write(content)

def write_sdc(period_ns):
    with open(ORIG_SDC) as f:
        content = f.read()
    content = re.sub(
        r'(set\s+clk_period\s+)[\d.]+',
        f'\\g<1>{period_ns}', content
    )
    with open(ORIG_SDC, "w") as f:
        f.write(content)

def clean_run():
    for sub in ["results", "logs", "reports"]:
        d = ORFS_FLOW / sub / PLATFORM / DESIGN / "base"
        if d.exists():
            shutil.rmtree(d)

def is_harmless_failure(log_path):
    """
    Return True if the only errors are known harmless ones
    (screenshot errors in headless WSL).
    The key check is whether 6_report.json was written,
    which means all real data was saved before the crash.
    """
    json_path = (ORFS_FLOW / "logs" / PLATFORM / DESIGN
                 / "base" / "6_report.json")
    if not json_path.exists():
        return False

    # also confirm the error is one we know is harmless
    if log_path.exists():
        text = log_path.read_text()
        has_harmless = any(e in text for e in HARMLESS_ERRORS)
        # make sure there is no real error before stage 6
        real_error = (
            "FLW-0024" in text or   # density exceeded
            "DPL-0036" in text or   # placement failed
            "Error: global_place" in text
        )
        return has_harmless and not real_error

    return json_path.exists()

def run_flow():
    """
    Run make. Returns (success, harmless_fail).
    success=True means make returned 0.
    harmless_fail=True means make failed but only due to screenshots.
    """
    env = os.environ.copy()
    env["OPENROAD_EXE"] = shutil.which("openroad") or ""
    env["YOSYS_EXE"]    = shutil.which("yosys")    or ""
    env["QT_QPA_PLATFORM"] = "offscreen"

    result = subprocess.run(
        ["make", f"DESIGN_CONFIG=./designs/{PLATFORM}/{DESIGN}/config.mk"],
        cwd=str(ORFS_FLOW),
        env=env,
        timeout=600,
    )

    if result.returncode == 0:
        return True, False

    # check if it is only the harmless screenshot error
    log_path = (ORFS_FLOW / "logs" / PLATFORM / DESIGN
                / "base" / "6_report.log")
    if is_harmless_failure(log_path):
        return False, True

    return False, False

def verify_config():
    with open(ORIG_CFG) as f:
        for line in f:
            if any(k in line for k in
                   ["CORE_UTILIZATION", "PLACE_DENSITY_LB_ADDON"]):
                print(f"  config: {line.strip()}")
    with open(ORIG_SDC) as f:
        for line in f:
            if "clk_period" in line and line.strip().startswith("set"):
                print(f"  sdc:    {line.strip()}")
                break

def main():
    cfg_bak = ORIG_CFG.with_suffix(".mk.bak")
    sdc_bak = ORIG_SDC.with_suffix(".sdc.bak")
    shutil.copy(ORIG_CFG, cfg_bak)
    shutil.copy(ORIG_SDC, sdc_bak)
    print(f"Backed up config.mk      -> {cfg_bak.name}")
    print(f"Backed up constraint.sdc -> {sdc_bak.name}")
    print(f"\nSweep grid:")
    print(f"  Utilizations : {UTILIZATIONS}")
    print(f"  Clock periods: {CLOCK_PERIODS} ns")
    print(f"  Total runs   : {len(UTILIZATIONS) * len(CLOCK_PERIODS)}")

    total   = len(UTILIZATIONS) * len(CLOCK_PERIODS)
    saved   = 0
    skipped = 0

    try:
        for util in UTILIZATIONS:
            for period in CLOCK_PERIODS:
                run_name = f"util{util}_clk{int(period*100)}"
                run_num  = saved + skipped + 1
                print(f"\n{'='*60}")
                print(f"Run {run_num}/{total}: "
                      f"util={util}%  clock={period}ns  ({run_name})")
                print(f"{'='*60}")

                write_config(util)
                write_sdc(period)
                verify_config()
                clean_run()

                t0 = time.time()
                success, harmless = run_flow()
                elapsed = time.time() - t0

                if success:
                    print(f"  Flow completed cleanly in {elapsed:.0f}s")
                elif harmless:
                    print(f"  Flow completed in {elapsed:.0f}s "
                          f"(screenshot error only, data is intact)")
                else:
                    print(f"  FAILED after {elapsed:.0f}s -- skipping")
                    skipped += 1
                    continue

                row = parse_run(
                    str(ORFS_FLOW),
                    design=DESIGN,
                    platform=PLATFORM,
                    run_name="base"
                )

                if row:
                    row["run"] = run_name
                    append_to_csv(row, str(OUTPUT_CSV))
                    print(f"  wns={row['wns']}  "
                          f"tns={row['tns']}  "
                          f"violations={row['setup_violations']}")
                    saved += 1
                else:
                    print("  Parser found no data -- skipping")
                    skipped += 1

    finally:
        shutil.copy(cfg_bak, ORIG_CFG)
        shutil.copy(sdc_bak, ORIG_SDC)
        print(f"\nRestored original config.mk and constraint.sdc")
        print(f"Sweep done: {saved}/{total} runs saved to {OUTPUT_CSV}")

if __name__ == "__main__":
    main()
