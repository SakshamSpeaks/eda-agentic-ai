# =============================================================
# Phase 5: Offline ECO-loop replay (no new STA runs)
# =============================================================
# For each held-out run, rank candidate moves with each method,
# "try" the top-k (look up recorded improvement_tns), keep only
# moves that help, and measure the fraction of the achievable
# TNS gain recovered vs the number of trials (STA calls).
# =============================================================
import pandas as pd
import numpy as np
import os, warnings
warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_DIR    = "/home/ysaksham/eda_agentic_ai/eco_ml/data"
RESULTS_DIR = "/home/ysaksham/eda_agentic_ai/eco_ml/outputs/results"
PLOTS_DIR   = "/home/ysaksham/eda_agentic_ai/eco_ml/outputs/plots"
os.makedirs(PLOTS_DIR, exist_ok=True)

EXPS      = {"A": "gcd", "B": "ibex"}          # experiment -> TEST design
N_RANDOM  = 200
GRID      = np.round(np.arange(0.01, 1.0001, 0.01), 2)
BUDGETS   = [0.02, 0.05, 0.10, 0.20, 0.30, 0.50]
TARGETS   = [0.5, 0.8]
METHODS   = ["xgb_help", "xgb_strong", "logreg_help", "heuristic_worst_slack"]
rng       = np.random.default_rng(42)

df = pd.read_csv(os.path.join(DATA_DIR, "eco_labeled.csv"))

# -------------------------------------------------------------
# Load test-design candidates and align with saved predictions
# -------------------------------------------------------------
def load_candidates(exp, test_design):
    te = df[df["design"] == test_design].reset_index(drop=True)
    ph = pd.read_csv(os.path.join(RESULTS_DIR, f"final_preds_exp{exp}_y_help.csv"))
    ps = pd.read_csv(os.path.join(RESULTS_DIR, f"final_preds_exp{exp}_y_strong.csv"))
    assert len(te) == len(ph) == len(ps), "row count mismatch"
    assert (te["run_id"].values == ph["run_id"].values).all(), "run_id order mismatch"
    assert (ph["gate_id"].values == ps["gate_id"].values).all(), "gate order mismatch"
    return pd.DataFrame({
        "run_id": te["run_id"].values,
        "gate_id": ph["gate_id"].values,
        "gain": te["improvement_tns"].values,          # ns, positive = TNS improved
        "xgb_help": ph["p_xgb"].values,
        "xgb_strong": ps["p_xgb"].values,
        "logreg_help": ph["p_logreg"].values,
        "heuristic_worst_slack": ph["s_heuristic"].values,
    })

def curve(gains_in_order, total, n):
    """Fraction of achievable gain recovered after trying top frac of moves.
    A tried move is kept only if it helps (harmful moves are reverted)."""
    cum = np.cumsum(np.clip(gains_in_order, 0, None))
    ks = np.clip(np.ceil(GRID * n).astype(int), 1, n)
    return cum[ks - 1] / total

curve_store, diag_rows = {}, []

for exp, test_design in EXPS.items():
    cand = load_candidates(exp, test_design)
    store = {m: [] for m in METHODS + ["random", "oracle"]}
    run_names = []

    for run_id, g in cand.groupby("run_id", sort=False):
        g = g.reset_index(drop=True)
        # Oracle: best move per gate, ordered by true gain
        best = g.sort_values("gain", ascending=False, kind="mergesort") \
                .drop_duplicates("gate_id")
        kept = np.clip(best["gain"].values, 0, None)
        total = kept.sum()
        top5_share = np.sort(kept)[::-1][:5].sum() / total if total > 0 else np.nan
        diag_rows.append({
            "exp": exp, "run_id": run_id, "rows": len(g),
            "unique_gates": g["gate_id"].nunique(),
            "dup_row_share": round(1 - g["gate_id"].nunique() / len(g), 3),
            "n_helpful_gates": int((best["gain"] >= 0.001).sum()),
            "achievable_gain_ns": round(total, 4),
            "top5_moves_share_of_gain": round(top5_share, 3)})
        if total <= 0:
            continue
        n = len(best)
        run_names.append(run_id)
        store["oracle"].append(curve(best["gain"].values, total, n))
        for m in METHODS:
            s = g.sort_values(m, ascending=False, kind="mergesort") \
                 .drop_duplicates("gate_id")
            store[m].append(curve(s["gain"].values, total, n))
        rc = np.zeros(len(GRID))
        for _ in range(N_RANDOM):
            s = g.sample(frac=1.0, random_state=int(rng.integers(1_000_000_000))) \
                 .drop_duplicates("gate_id")
            rc += curve(s["gain"].values, total, n)
        store["random"].append(rc / N_RANDOM)

    curve_store[exp] = {"runs": run_names,
                        "per_run": store,
                        "macro": {m: np.mean(v, axis=0) for m, v in store.items()}}

# =============================================================
# REPORT
# =============================================================
print("=" * 60)
print("PHASE 5: OFFLINE ECO REPLAY")
print("=" * 60)

print("\n1. Run diagnostics (test designs)")
diag = pd.DataFrame(diag_rows)
print(diag.to_string(index=False))
diag.to_csv(os.path.join(RESULTS_DIR, "08_run_diagnostics.csv"), index=False)

order = ["oracle"] + METHODS + ["random"]
all_rows = []
for exp, test_design in EXPS.items():
    macro = curve_store[exp]["macro"]
    print("\n" + "=" * 60)
    print(f"EXPERIMENT {exp}: test={test_design}, runs={curve_store[exp]['runs']}")
    print("=" * 60)

    print("\n2. Fraction of achievable TNS gain recovered, "
          "by % of moves tried (mean over runs)")
    tab = {}
    for m in order:
        tab[m] = [round(macro[m][np.where(np.isclose(GRID, b))[0][0]], 3) for b in BUDGETS]
    t = pd.DataFrame(tab, index=[f"{int(b*100)}%" for b in BUDGETS]).T
    print(t.to_string())
    for m in order:
        for b in BUDGETS:
            all_rows.append({"exp": exp, "method": m, "budget": b,
                             "recovered": macro[m][np.where(np.isclose(GRID, b))[0][0]]})

    print("\n3. Smallest % of moves tried to recover X% of achievable gain")
    rows = []
    for m in order:
        r = {"method": m}
        for tg in TARGETS:
            ok = macro[m] >= tg
            r[f"to_reach_{int(tg*100)}%"] = int(GRID[np.argmax(ok)] * 100) if ok.any() else np.nan
        rows.append(r)
    t3 = pd.DataFrame(rows).set_index("method")
    print(t3.to_string())
    rnd = t3.loc["random"]
    for m in METHODS:
        for tg in TARGETS:
            col = f"to_reach_{int(tg*100)}%"
            if pd.notna(t3.loc[m, col]) and pd.notna(rnd[col]):
                saved = (1 - t3.loc[m, col] / rnd[col]) * 100
                print(f"   {m:<24} reaches {int(tg*100)}% with {saved:+.0f}% "
                      f"fewer trials than random")

    print("\n4. Per-run recovery at 10% of moves tried")
    i10 = np.where(np.isclose(GRID, 0.10))[0][0]
    pr = {m: [round(v[i10], 3) for v in curve_store[exp]["per_run"][m]] for m in order}
    print(pd.DataFrame(pr, index=curve_store[exp]["runs"]).to_string())

pd.DataFrame(all_rows).to_csv(os.path.join(RESULTS_DIR, "08_replay_results.csv"), index=False)

# --- Plot ---
colors = {"oracle": "black", "xgb_help": "tab:red", "xgb_strong": "tab:orange",
          "logreg_help": "tab:blue", "heuristic_worst_slack": "tab:green",
          "random": "gray"}
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for ax, (exp, test_design) in zip(axes, EXPS.items()):
    for m in order:
        ax.plot(GRID * 100, curve_store[exp]["macro"][m], label=m,
                color=colors[m], lw=2 if m in ("oracle", "xgb_help") else 1.4,
                ls="--" if m in ("oracle", "random") else "-")
    ax.set_title(f"Exp {exp}: test={test_design}")
    ax.set_xlabel("% of candidate moves tried (STA calls)")
    ax.set_ylabel("Fraction of achievable TNS gain recovered")
    ax.set_ylim(0, 1.02); ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "08_eco_replay.png"), dpi=150)
plt.close()
print(f"\nSaved plot: {os.path.join(PLOTS_DIR, '08_eco_replay.png')}")
print("Phase 5 COMPLETE. Paste the text output.")
