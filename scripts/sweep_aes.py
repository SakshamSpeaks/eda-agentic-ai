"""
AES sweep on nangate45.

Key differences from gcd/ibex sweep:
1. aes uses FLOORPLAN_DEF so CORE_UTILIZATION cannot be varied
2. We vary clock period and TNS_END_PERCENT instead
3. Clock period baseline is 0.82ns (1220 MHz)
4. Natural fmax from baseline run: 0.843ns (1186 MHz)

Sweep grid:
  Clock periods    : [0.60, 0.70, 0.82, 1.0, 1.2, 1.5] ns
  TNS_END_PERCENT  : [50, 75, 100]
  Total            : 6 x 3 = 18 runs
  Estimated time   : 18 x 15 min = ~4.5 hours
"""

import os, re, subprocess, shutil, time, sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path.home() / "eda_agentic_ai" / "scripts"))
from parse_run import parse_run, append_to_csv

ORFS_FLOW  = Path(os.path.expanduser("~/OpenROAD-flow-scripts/flow"))
DESIGN     = "aes"
PLATFORM   = "nangate45"
OUTPUT_CSV = Path(os.path.expanduser(
    "~/eda_agentic_ai/data/aes_runs.csv"))
ORIG_CFG   = ORFS_FLOW / "designs" / PLATFORM / DESIGN / "config.mk"
ORIG_SDC   = ORFS_FLOW / "designs" / PLATFORM / DESIGN / "constraint.sdc"

# ── sweep grid ─────────────────────────────────────────────────────────
# Natural fmax = 0.843ns. Grid covers tight to very easy.
# Cannot vary utilization because aes uses a fixed floorplan DEF.
CLOCK_PERIODS    = [0.60, 0.70, 0.82, 1.0, 1.2, 1.5]
TNS_END_PERCENTS = [50, 75, 100]

HARMLESS_ERRORS = ["STA-2204", "GUI-0070"]
REAL_ERRORS     = [
    "FLW-0024", "DPL-0036",
    "Error: global_place",
    "cannot be placed",
]


def load_existing():
    existing = set()
    if OUTPUT_CSV.exists():
        df = pd.read_csv(OUTPUT_CSV)
        existing.update(df["run"].tolist())
    print(f"Existing aes runs: {len(existing)}")
    return existing


def run_name(period, tns):
    p = str(period).replace('.', 'p')
    return f"aes_clk{p}_t{tns}"


def write_sdc(period):
    content = ORIG_SDC.read_text()
    content = re.sub(
        r'(set\s+clk_period\s+)[\d.]+',
        f'\\g<1>{period}',
        content
    )
    ORIG_SDC.write_text(content)


def write_config(tns_pct):
    content = ORIG_CFG.read_text()
    # TNS_END_PERCENT exists in config.mk
    content = re.sub(
        r'(export\s+TNS_END_PERCENT\s*=\s*)\S+',
        f'\\g<1>{tns_pct}',
        content
    )
    # set PLACE_DENSITY_LB_ADDON to 0.0 to avoid density overflow
    content = re.sub(
        r'(export\s+PLACE_DENSITY_LB_ADDON\s*=\s*)\S+',
        r'\g<1>0.0',
        content
    )
    ORIG_CFG.write_text(content)


def verify_settings(period, tns):
    for line in ORIG_SDC.read_text().splitlines():
        if line.strip().startswith("set clk_period"):
            print(f"  sdc   : {line.strip()}")
            break
    for line in ORIG_CFG.read_text().splitlines():
        if "TNS_END_PERCENT" in line:
            print(f"  config: {line.strip()}")
            break


def clean_run():
    for sub in ["results", "logs", "reports"]:
        d = ORFS_FLOW / sub / PLATFORM / DESIGN / "base"
        if d.exists():
            shutil.rmtree(d)


def is_harmless():
    json_ok = (ORFS_FLOW / "logs" / PLATFORM / DESIGN
               / "base" / "6_report.json").exists()
    if not json_ok:
        return False
    log = (ORFS_FLOW / "logs" / PLATFORM / DESIGN
           / "base" / "6_report.log")
    if log.exists():
        text = log.read_text()
        return (any(e in text for e in HARMLESS_ERRORS) and
                not any(e in text for e in REAL_ERRORS))
    return json_ok


def run_flow():
    env = os.environ.copy()
    env["OPENROAD_EXE"]    = shutil.which("openroad") or ""
    env["YOSYS_EXE"]       = shutil.which("yosys")    or ""
    env["QT_QPA_PLATFORM"] = "offscreen"
    r = subprocess.run(
        ["make",
         f"DESIGN_CONFIG=./designs/{PLATFORM}/{DESIGN}/config.mk"],
        cwd=str(ORFS_FLOW),
        env=env,
        timeout=3600,
    )
    if r.returncode == 0:
        return True, False
    return False, is_harmless()


def main():
    cfg_bak = ORIG_CFG.with_suffix(".mk.bak")
    sdc_bak = ORIG_SDC.with_suffix(".sdc.bak")
    shutil.copy(ORIG_CFG, cfg_bak)
    shutil.copy(ORIG_SDC, sdc_bak)
    print(f"Backed up config.mk      -> {cfg_bak.name}")
    print(f"Backed up constraint.sdc -> {sdc_bak.name}")

    existing = load_existing()

    # build run list skipping existing
    runs = []
    for c in CLOCK_PERIODS:
        for t in TNS_END_PERCENTS:
            name = run_name(c, t)
            if name not in existing:
                runs.append((c, t, name))

    total   = len(runs)
    saved   = 0
    skipped = 0

    print(f"\nAES Sweep on nangate45")
    print(f"Clock periods    : {CLOCK_PERIODS} ns")
    print(f"TNS_END_PERCENT  : {TNS_END_PERCENTS}")
    print(f"New runs         : {total}")
    print(f"Already done     : {len(existing)}")
    print(f"Estimated time   : {total*15//60}h {total*15%60}m "
          f"to {total*20//60}h {total*20%60}m")
    print(f"Output           : {OUTPUT_CSV}")
    print(f"\nNote: utilization is fixed by FLOORPLAN_DEF")
    print(f"      only clock period and TNS repair vary")

    try:
        for i, (period, tns, name) in enumerate(runs):
            print(f"\n{'='*55}")
            print(f"Run {i+1}/{total}: {name}")
            print(f"  clk={period}ns  "
                  f"tns_pct={tns}  "
                  f"(natural fmax=0.843ns)")
            print(f"{'='*55}")

            write_sdc(period)
            write_config(tns)
            verify_settings(period, tns)
            clean_run()

            t0 = time.time()
            success, harmless = run_flow()
            elapsed = time.time() - t0
            mins    = int(elapsed // 60)
            secs    = int(elapsed % 60)

            if success:
                print(f"  Done in {mins}m {secs}s")
            elif harmless:
                print(f"  Done in {mins}m {secs}s "
                      f"(screenshot only, data intact)")
            else:
                print(f"  FAILED after {mins}m {secs}s -- skipping")
                skipped += 1
                continue

            row = parse_run(
                str(ORFS_FLOW), DESIGN, PLATFORM, "base")
            if row:
                row["run"]             = name
                row["tns_end_percent"] = tns
                append_to_csv(row, str(OUTPUT_CSV))
                print(f"  Saved row {saved+1}: "
                      f"wns={row['wns']}  "
                      f"tns={row['tns']}  "
                      f"violations={row['setup_violations']}")
                saved += 1
            else:
                print("  Parser found nothing -- skipping")
                skipped += 1

    except KeyboardInterrupt:
        print(f"\nInterrupted after {saved} runs")

    finally:
        shutil.copy(cfg_bak, ORIG_CFG)
        shutil.copy(sdc_bak, ORIG_SDC)
        print(f"\nRestored original config.mk and constraint.sdc")
        print(f"\nAES sweep complete: {saved}/{total} saved")
        print(f"Output: {OUTPUT_CSV}")
        if OUTPUT_CSV.exists():
            df = pd.read_csv(OUTPUT_CSV)
            print(f"\nSummary table:")
            print(f"{'Run':<22} {'clk':>5} {'wns':>8} "
                  f"{'viol':>6} {'power':>10}")
            print("-" * 55)
            for _, r in df.iterrows():
                print(f"{r['run']:<22} "
                      f"{str(r['clock_period_ns']):>5} "
                      f"{float(r['wns']):>8.3f} "
                      f"{str(r['setup_violations']):>6} "
                      f"{float(r['power_total_w']):>10.4f}")


if __name__ == "__main__":
    main()
