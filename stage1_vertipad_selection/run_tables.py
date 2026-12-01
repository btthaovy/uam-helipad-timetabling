"""Run the Pareto sweeps of all scenarios (energy-based noise objective f3 =
total acoustic energy, cumulative noise constraint) and save each scenario
into results/<folder>/.

Scenarios (all other parameters at the baseline below):
  baseline     : P=20                                -> outputs_20
  source level : L_src_dBA = 60, 66, 72, 78, 84      -> outputs_Lsrc_<L>dBA
  network size : P = 10, 20, 30, 40 (D_min=1.0 at 40) -> outputs_<P>
The labels in the first column of SCENARIOS are written to the "table"
column of results/summary_tables.csv.

Besides f3, each solution also gets two descriptors computed from the
cumulative level at each noise-sensitive location: the highest level at any
location and the number of locations at or above DESCRIPTOR_THRESHOLD_DBA.
A summary of the max-coverage solution of every scenario is written to
results/summary_tables.csv.

Usage:
    python run_tables.py
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).parent / "src"))

import data_prep as dp
from model import build_model_data
from pareto import run_pareto_sweep
from visualize import plot_pareto_2d, plot_selected_map

# Output folder; override with the OUT_ROOT environment variable to keep earlier runs.
OUT_ROOT = Path(os.environ.get("OUT_ROOT", "results"))
DESCRIPTOR_THRESHOLD_DBA = 55.0

BASELINE = {
    "P": 20,
    "D_min_km": 1.5,
    "N_max_dBA": 65.0,
    "omega_radius_m": 400,
    "R_cov_km": 3.0,
    "L_src_dBA": 72.0,
    "n_urban": 2.6,
    "alpha_atm": 0.0,
}

# (table, folder, overrides). P=40 is infeasible at D_min=1.5 km, so it uses 1.0 km.
SCENARIOS = [
    ("Table 4/5/6", "outputs_20", {}),
    ("Table 6", "outputs_10", {"P": 10}),
    ("Table 6", "outputs_30", {"P": 30}),
    ("Table 6", "outputs_40", {"P": 40, "D_min_km": 1.0}),
    ("Table 5", "outputs_Lsrc_60dBA", {"L_src_dBA": 60.0}),
    ("Table 5", "outputs_Lsrc_66dBA", {"L_src_dBA": 66.0}),
    ("Table 5", "outputs_Lsrc_72dBA", {"L_src_dBA": 72.0}),
    ("Table 5", "outputs_Lsrc_78dBA", {"L_src_dBA": 78.0}),
    ("Table 5", "outputs_Lsrc_84dBA", {"L_src_dBA": 84.0}),
]


def noise_descriptors(N_jk, x):
    """Highest cumulative level at any receptor and number of receptors at or
    above the descriptor threshold, for selection vector x."""
    level_k = 10 * np.log10((10 ** (N_jk[x == 1] / 10)).sum(axis=0))
    return float(level_k.max()), int((level_k >= DESCRIPTOR_THRESHOLD_DBA).sum())


def main():
    base_cfg = yaml.safe_load(open("config.yaml"))
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    summary = []

    for table, folder, overrides in SCENARIOS:
        cfg = json.loads(json.dumps(base_cfg))  # deep copy
        cfg["model"].update(BASELINE)
        cfg["model"].update(overrides)
        mcfg = cfg["model"]

        out_dir = OUT_ROOT / folder
        out_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n=== {folder}  ({table}; overrides: {overrides or 'baseline'}) ===")
        t0 = time.time()
        prep = dp.build_all(cfg)
        helipad_df = prep["helipad_df"]
        k_df = prep["k_df"]
        N_jk = prep["N_jk"]
        md = build_model_data(prep, cfg)
        n_eligible = int((~md.forced_zero).sum())
        print(f"  eligible helipads: {n_eligible}/{len(md.R_j)}")

        pareto, all_solutions, ranges = run_pareto_sweep(
            md, n_eps2=cfg["pareto"]["n_eps2"], n_eps3=cfg["pareto"]["n_eps3"],
            time_limit=cfg["pareto"]["time_limit_sec"], verbose=False,
        )
        print(f"  solves={len(all_solutions)} pareto={len(pareto)} elapsed={time.time()-t0:.1f}s")

        pareto_rows = []
        for i, s in enumerate(pareto):
            max_level, n_above = noise_descriptors(N_jk, s["x"])
            pareto_rows.append({
                "solution_id": i,
                "f1_coverage": s["f1_coverage"],
                "f2_risk": s["f2_risk"],
                "f3_noise": s["f3_noise"],
                "max_level_dBA": max_level,
                f"n_ge_{DESCRIPTOR_THRESHOLD_DBA:.0f}dBA": n_above,
                "n_selected": int(s["x"].sum()),
                "mip_gap": s["mip_gap"],
                "eps2": s["eps2"],
                "eps3": s["eps3"],
                "selected_j_ids": ";".join(helipad_df.loc[s["x"] == 1, "j_id"].astype(str)),
            })
        pareto_df = pd.DataFrame(pareto_rows)
        pareto_df.to_csv(out_dir / "pareto_solutions.csv", index=False)

        with open(out_dir / "feasible_ranges.json", "w") as f:
            json.dump(ranges, f, indent=2)
        with open(out_dir / "model_parameters.json", "w") as f:
            json.dump(mcfg, f, indent=2)

        plot_pareto_2d(pareto, all_solutions, out_dir / "pareto_front.png")

        if pareto:
            best = pareto[0]  # highest coverage among Pareto-optimal (sorted first)
            plot_selected_map(
                helipad_df, best["x"], k_df, out_dir / "selected_vertiports_map.html",
                r_cov_km=mcfg["R_cov_km"], zones_df=prep["zones_df"], grid_df=prep["grid_df"],
            )
            selected_df = helipad_df.loc[best["x"] == 1, ["j_id", "name", "lat", "lon"]]
            selected_df.to_excel(out_dir / "selected_vertiports_latlon.xlsx", index=False)

            b = pareto_df.iloc[0]
            summary.append({
                "table": table, "folder": folder,
                "P": mcfg["P"], "L_src_dBA": mcfg["L_src_dBA"], "D_min_km": mcfg["D_min_km"],
                "n_receptors": N_jk.shape[1], "eligible_sites": n_eligible,
                "pareto_count": len(pareto_df),
                "best_f1_coverage": b["f1_coverage"], "best_f2_risk": b["f2_risk"], "best_f3_noise": b["f3_noise"],
                "best_max_level_dBA": b["max_level_dBA"],
                f"best_n_ge_{DESCRIPTOR_THRESHOLD_DBA:.0f}dBA": b[f"n_ge_{DESCRIPTOR_THRESHOLD_DBA:.0f}dBA"],
                "coverage_per_vertiport": b["f1_coverage"] / mcfg["P"],
                "front_max_level_dBA": pareto_df["max_level_dBA"].max(),
                "worst_mip_gap": pareto_df["mip_gap"].max(),
            })
            print(f"  best: f1={b['f1_coverage']:.0f} f2={b['f2_risk']:.0f} f3={b['f3_noise']:.4e}")

        print(f"  Saved outputs to {out_dir}/")

    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(OUT_ROOT / "summary_tables.csv", index=False)
    print(f"\nSaved {OUT_ROOT/'summary_tables.csv'}")


if __name__ == "__main__":
    main()
