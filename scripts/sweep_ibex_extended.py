"""
Extended IBEX sweep.
Target: ~100 new rows.
"""
import os, re, subprocess, shutil, time, sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path.home() / "eda_agentic_ai" / "scripts"))
from parse_run import parse_run, append_to_csv

ORFS_FLOW  = Path(os.path.expanduser("~/OpenROAD-flow-scripts/flow"))
DESIGN     = "ibex"
PLATFORM   = "nangate45"
OUTPUT_CSV = Path(os.path.expanduser(
    "~/eda_agentic_ai/data/ibex_extended.csv"))
ORIG_CFG   = ORFS_FLOW / "designs" / PLATFORM / DESIGN / "config.mk"
ORIG_SDC   = ORFS_FLOW / "designs" / PLATFORM / DESIGN / "constraint.sdc"

UTILIZATIONS     = [30, 35, 40, 45, 50, 55, 60, 65, 70]
CLOCK_PERIODS    = [1.5, 1.8, 2.0, 2.2, 2.5, 2.8]
TNS_END_PERCENTS = [50, 100]

HARMLESS_ERRORS = ["STA-2204", "GUI-0070"]
REAL_ERRORS     = ["FLW-0024", "DPL-0036",
                   "Error: global_place", "cannot be placed"]


def load_existing():
    existing = set()
    for fname in ["ibex_runs.csv", "ibex_extended.csv"]:
        p = Path(os.path.expanduser(
            f"~/eda_agentic_ai/data/{fname}"))
        if p.exists():
            df = pd.read_csv(p)
            existing.update(df["run"].tolist())
    print(f"Found {len(existing)} existing ibex runs to skip")
    return existing


def run_name(util, period, tns):
    p_str = str(period).replace('.', 'p')
    return f"ibex_u{util}_c{p_str}_t{tns}"


def write_config(util, tns_pct):
    content = ORIG_CFG.read_text()
    content = re.sub(
        r'(export\s+CORE_UTILIZATION\s*\??=\s*)\S+',
        f'\\g<1>{util}', content)
    content = re.sub(
        r'(export\s+PLACE_DENSITY_LB_ADDON\s*=\s*)\S+',
        r'\g<1>0.0', content)
    content = re.sub(
        r'(export\s+TNS_END_PERCENT\s*=\s*)\S+',
        f'\\g<1>{tns_pct}', content)
    ORIG_CFG.write_text(content)


def write_sdc(period):
    content = ORIG_SDC.read_text()
    content = re.sub(
        r'(set\s+clk_period\s+)[\d.]+',
        f'\\g<1>{period}', content)
    ORIG_SDC.write_text(content)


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
        cwd=str(ORFS_FLOW), env=env, timeout=3600)
    if r.returncode == 0:
        return True, False
    return False, is_harmless()


def main():
    cfg_bak = ORIG_CFG.with_suffix(".mk.bak")
    sdc_bak = ORIG_SDC.with_suffix(".sdc.bak")
    shutil.copy(ORIG_CFG, cfg_bak)
    shutil.copy(ORIG_SDC, sdc_bak)

    existing = load_existing()

    runs = []
    for u in UTILIZATIONS:
        for c in CLOCK_PERIODS:
            for t in TNS_END_PERCENTS:
                name = run_name(u, c, t)
                if name not in existing:
                    runs.append((u, c, t, name))

    total   = len(runs)
    saved   = 0
    skipped = 0

    print(f"\nIBEX Extended Sweep")
    print(f"New runs to attempt: {total}")
    print(f"Output: {OUTPUT_CSV}")
    print(f"Estimated time: {total*20//60}-{total*30//60} minutes")

    try:
        for i, (util, period, tns, name) in enumerate(runs):
            print(f"\n{'='*55}")
            print(f"Run {i+1}/{total}: {name}")
            print(f"  util={util}%  clk={period}ns  tns_pct={tns}")
            print(f"{'='*55}")

            write_config(util, tns)
            write_sdc(period)
            clean_run()

            t0 = time.time()
            success, harmless = run_flow()
            elapsed = time.time() - t0
            mins, secs = int(elapsed//60), int(elapsed%60)

            if success:
                print(f"  Done in {mins}m {secs}s")
            elif harmless:
                print(f"  Done in {mins}m {secs}s "
                      f"(screenshot only)")
            else:
                print(f"  FAILED after {mins}m {secs}s")
                skipped += 1
                continue

            row = parse_run(str(ORFS_FLOW),
                            DESIGN, PLATFORM, "base")
            if row:
                row["run"]             = name
                row["tns_end_percent"] = tns
                append_to_csv(row, str(OUTPUT_CSV))
                print(f"  wns={row['wns']}  "
                      f"violations={row['setup_violations']}")
                saved += 1
            else:
                print("  Parser found nothing")
                skipped += 1

    finally:
        shutil.copy(cfg_bak, ORIG_CFG)
        shutil.copy(sdc_bak, ORIG_SDC)
        print(f"\nRestored originals")
        print(f"Saved: {saved}/{total}")

if __name__ == "__main__":
    main()
