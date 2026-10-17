import json
import csv
import os
import re
from pathlib import Path


def safe_get(d, key, default=None):
    return d.get(key, default)


def load_json(path):
    p = Path(path)
    if not p.exists():
        return {}
    with open(p) as f:
        return json.load(f)


def parse_config(cfg_path):
    """Read config.mk and return key=value pairs."""
    config = {}
    p = Path(cfg_path)
    if not p.exists():
        return config
    with open(p) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            for sep in ("?=", ":=", "="):
                if sep in line:
                    k, _, v = line.partition(sep)
                    k = k.replace("export", "").strip()
                    config[k.strip()] = v.strip()
                    break
    return config


def parse_sdc_clock(sdc_path):
    """Read constraint.sdc and extract clock period in ns."""
    p = Path(sdc_path)
    if not p.exists():
        return None
    with open(p) as f:
        for line in f:
            m = re.search(r'set\s+clk_period\s+([\d.]+)', line)
            if m:
                return float(m.group(1))
    return None


def parse_run(orfs_flow, design, platform, run_name="base"):
    base    = Path(orfs_flow)
    log_dir = base / "logs"    / platform / design / run_name
    cfg     = base / "designs" / platform / design / "config.mk"
    sdc     = base / "designs" / platform / design / "constraint.sdc"

    synth  = load_json(log_dir / "1_synth.json")
    fp     = load_json(log_dir / "2_1_floorplan.json")
    gp     = load_json(log_dir / "3_3_place_gp.json")
    rs     = load_json(log_dir / "3_4_place_resized.json")
    dp     = load_json(log_dir / "3_5_place_dp.json")
    cts    = load_json(log_dir / "4_1_cts.json")
    grt    = load_json(log_dir / "5_1_grt.json")
    route  = load_json(log_dir / "5_2_route.json")
    final  = load_json(log_dir / "6_report.json")

    if not final:
        print(f"ERROR: 6_report.json not found in {log_dir}")
        return None

    config = parse_config(cfg)
    clk_ns = parse_sdc_clock(sdc)

    row = {
        # ── identity ──────────────────────────────────────────────────
        "design":   design,
        "platform": platform,
        "run":      run_name,

        # ── design settings (the sweep knobs) ─────────────────────────
        # clock_period_ns: how fast the clock runs
        # shorter period = harder timing = more violations expected
        "clock_period_ns":   clk_ns,
        "core_utilization":  config.get("CORE_UTILIZATION"),
        "place_density_addon":config.get("PLACE_DENSITY_LB_ADDON"),
        "tns_end_percent":   config.get("TNS_END_PERCENT"),

        # ── stage 1: synthesis ────────────────────────────────────────
        "synth_cell_count":  safe_get(synth, "synth__design__instance__count"),
        "synth_area_um2":    safe_get(synth, "synth__design__instance__area"),
        "synth_nets":        safe_get(synth, "synth__design__nets"),

        # ── stage 2: floorplan ────────────────────────────────────────
        "fp_wns":            safe_get(fp, "floorplan__timing__setup__ws"),
        "fp_tns":            safe_get(fp, "floorplan__timing__setup__tns"),
        "fp_utilization":    safe_get(fp, "floorplan__design__instance__utilization"),
        "fp_core_area":      safe_get(fp, "floorplan__design__core__area"),
        "fp_die_area":       safe_get(fp, "floorplan__design__die__area"),

        # ── stage 3: global placement ─────────────────────────────────
        "gp_wns":            safe_get(gp, "globalplace__timing__setup__ws"),
        "gp_tns":            safe_get(gp, "globalplace__timing__setup__tns"),
        "gp_cell_count":     safe_get(gp, "globalplace__design__instance__count"),
        "gp_utilization":    safe_get(gp, "globalplace__design__instance__utilization"),

        # ── stage 3: resizing ─────────────────────────────────────────
        "resize_violations": safe_get(rs, "placeopt__timing__drv__setup_violation_count"),
        "resize_wns":        safe_get(rs, "placeopt__timing__setup__ws"),
        "resize_tns":        safe_get(rs, "placeopt__timing__setup__tns"),

        # ── stage 3: detailed placement ───────────────────────────────
        "dp_wirelength_est": safe_get(dp, "detailedplace__route__wirelength__estimated"),
        "dp_displacement_max":safe_get(dp,"detailedplace__design__instance__displacement__max"),
        "dp_utilization":    safe_get(dp, "detailedplace__design__instance__utilization"),

        # ── stage 4: clock tree ───────────────────────────────────────
        "cts_wns":           safe_get(cts, "cts__timing__setup__ws"),
        "cts_tns":           safe_get(cts, "cts__timing__setup__tns"),
        "cts_skew_setup":    safe_get(cts, "cts__clock__skew__setup"),
        "cts_buffers":       safe_get(cts, "cts__design__instance__count__setup_buffer"),
        "cts_cell_count":    safe_get(cts, "cts__design__instance__count"),

        # ── stage 5: global routing ───────────────────────────────────
        "grt_wirelength":    safe_get(grt, "globalroute__global_route__wirelength"),
        "grt_vias":          safe_get(grt, "globalroute__global_route__vias"),
        "grt_wns":           safe_get(grt, "globalroute__timing__setup__ws"),
        "grt_tns":           safe_get(grt, "globalroute__timing__setup__tns"),
        "grt_utilization":   safe_get(grt, "globalroute__design__instance__utilization"),
        "grt_overflow":      safe_get(grt, "globalroute__route__overflow__total", 0),

        # ── stage 5: detailed routing ─────────────────────────────────
        "drc_errors_final":  safe_get(route, "detailedroute__route__drc_errors"),
        "route_wirelength":  safe_get(route, "detailedroute__route__wirelength"),
        "route_vias":        safe_get(route, "detailedroute__route__vias"),
        "drc_iter0":         safe_get(route, "detailedroute__route__drc_errors__iter:0"),

        # ── final results (ML prediction targets) ─────────────────────
        "wns":               safe_get(final, "finish__timing__setup__ws"),
        "tns":               safe_get(final, "finish__timing__setup__tns"),
        "hold_wns":          safe_get(final, "finish__timing__hold__ws"),
        "hold_tns":          safe_get(final, "finish__timing__hold__tns"),
        "setup_violations":  safe_get(final, "finish__timing__drv__setup_violation_count"),
        "fmax_hz":           safe_get(final, "finish__timing__fmax"),

        # ── final area ────────────────────────────────────────────────
        "core_area_um2":     safe_get(final, "finish__design__core__area"),
        "die_area_um2":      safe_get(final, "finish__design__die__area"),
        "instance_area_um2": safe_get(final, "finish__design__instance__area"),
        "final_utilization": safe_get(final, "finish__design__instance__utilization"),

        # ── final power ───────────────────────────────────────────────
        "power_total_w":     safe_get(final, "finish__power__total"),
        "power_internal_w":  safe_get(final, "finish__power__internal__total"),
        "power_switching_w": safe_get(final, "finish__power__switching__total"),
        "power_leakage_w":   safe_get(final, "finish__power__leakage__total"),

        # ── IR drop ───────────────────────────────────────────────────
        "ir_drop_worst_vdd": safe_get(final,
            "finish__design_powergrid__drop__worst__net:VDD__corner:default"),
        "ir_drop_avg_vdd":   safe_get(final,
            "finish__design_powergrid__drop__average__net:VDD__corner:default"),

        # ── cell counts ───────────────────────────────────────────────
        "buffers_final":     safe_get(final,
            "finish__design__instance__count__class:timing_repair_buffer"),
        "seq_cells_final":   safe_get(final,
            "finish__design__instance__count__class:sequential_cell"),
        "total_cells_final": safe_get(final, "finish__design__instance__count"),
    }
    return row


def append_to_csv(row, output_path):
    path   = Path(output_path)
    is_new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if is_new:
            writer.writeheader()
        writer.writerow(row)
    print(f"{'Created' if is_new else 'Appended'}: {output_path}")


if __name__ == "__main__":
    ORFS_FLOW = os.path.expanduser("~/OpenROAD-flow-scripts/flow")
    OUTPUT    = os.path.expanduser("~/eda_agentic_ai/data/runs.csv")

    if Path(OUTPUT).exists():
        Path(OUTPUT).unlink()
        print("Deleted old runs.csv")

    row = parse_run(ORFS_FLOW, design="gcd", platform="nangate45")
    if row:
        print("\n--- Parsed metrics ---")
        for k, v in row.items():
            print(f"  {k:30s}: {v}")
        append_to_csv(row, OUTPUT)
