# Stage 1: vertipad selection

Chooses `P` existing helipads in Seoul to convert into vertipads, with three
objectives and the ε-constraint method (Gurobi).

## Model

| | |
|---|---|
| max `f1 = Σ_u w_u y_u` | population covered within the service radius `C` |
| min `f2 = Σ_v R_v x_v` | ground risk: population inside the approach/departure corridor of radius `Ω` |
| min `f3 = Σ_v Σ_s φ_vs x_v` | acoustic energy received at hospitals, `φ_vs = 10^(N_vs/10)` |

Constraints: exactly `P` vertipads; a cell is covered only by a selected vertipad
within `C`; selected vertipads at least `D` apart; cumulative noise at each
hospital `<= N_max`; no vertipad inside a prohibited area (RK P73).
Noise at a hospital: `N_vs = max(0, L - 10 n log10(d_vs / d0))`, `d0 = 100 m`.

The Pareto set comes from a 10 x 10 grid of `(ε2, ε3)` bounds on `f2` and `f3`
(100 subproblems, MIP gap <= 0.01 %); dominated solutions are removed.

## Files

| File | Content |
|---|---|
| `config.yaml` | data paths and model parameters (baseline) |
| `run_tables.py` | runs the 9 scenarios (baseline, network size `P`, source level `L`) and writes `results/` |
| `src/data_prep.py` | helipads, demand grid (400 m cells), hospitals, prohibited areas, coverage, ground risk `R_v`, noise `N_vs` |
| `src/model.py` | Gurobi model (`x_v`, `y_u`), cumulative noise constraint |
| `src/pareto.py` | feasible ranges of `f2`, `f3`, ε-constraint sweep, dominance filter |
| `src/visualize.py` | Pareto plot and interactive map (folium) |

## Parameters (`config.yaml`, section `model`)

| Symbol | Key | Baseline |
|---|---|---|
| `P` | `P` | 20 |
| `C` | `R_cov_km` | 3.0 km |
| `D` | `D_min_km` | 1.5 km |
| `Ω` | `omega_radius_m` | 400 m |
| `N_max` | `N_max_dBA` | 65 dBA |
| `L` | `L_src_dBA` | 72 dBA at 100 m |
| `n` | `n_urban` | 2.6 |
| grid cell | `grid.cell_size_m` | 400 m |

`run_tables.py` sets these baseline values and then changes one parameter per
scenario: `P = 10, 30, 40` (`D = 1.0 km` at `P = 40`, infeasible otherwise) and
`L = 60, 66, 78, 84 dBA`.

## Running

```bash
cd stage1_vertipad_selection
python run_tables.py                   # writes results/
OUT_ROOT=new_results python run_tables.py   # keep the stored results
```

The full run can take several hours (9 scenarios x 100 MIPs, time limit 200 s each).
Needs a Gurobi licence.

## Results

`results/summary_tables.csv`: one row per scenario (max-coverage solution).

| Column | Meaning |
|---|---|
| `table`, `folder` | scenario group label, scenario folder |
| `P`, `L_src_dBA`, `D_min_km` | scenario parameters |
| `n_receptors`, `eligible_sites` | hospitals; helipads not excluded by airspace or noise |
| `pareto_count` | Pareto solutions |
| `best_f1_coverage`, `best_f2_risk`, `best_f3_noise` | objectives of the max-coverage solution |
| `best_max_level_dBA`, `best_n_ge_55dBA` | highest cumulative level at a hospital; hospitals at or above 55 dBA |
| `coverage_per_vertiport` | `f1 / P` |
| `front_max_level_dBA`, `worst_mip_gap` | over the whole Pareto set |

`results/outputs_20/` (baseline, `P = 20`):

| File | Content |
|---|---|
| `pareto_solutions.csv` | Pareto set: `f1`-`f3`, noise descriptors, MIP gap, `ε2`, `ε3`, selected helipad ids. Extreme solutions: 0 (max coverage), 24 (min risk), 22 (min noise) |
| `selected_vertiports_latlon.xlsx` | the 20 vertipads of solution 0 (`j_id`, name, lat, lon): input of Stage 2 |
| `pareto_front.png` | Pareto set: coverage vs. ground risk, coloured by noise |
| `vertiport_20.png` | selected network on the map: selected and unselected helipads, hospitals, no-fly zone |

## Data (`data/`)

| File | Content |
|---|---|
| `helipad_data.xlsx` | 401 candidate helipads (OurAirports) |
| `population_density.xlsx` | district population density (Seoul Open Data Plaza) |
| `hospital_location.csv` | hospitals (Seoul Open Data Plaza, CP949); codes A (general hospital) and B (hospital) are used: 328 sites |
| `seoul_gu_boundaries.geojson` | district boundaries (southkorea/seoul-maps, 2015) |
| `restricted_zones_P73_2026.xlsx` | prohibited area RK P73 (AIP ENR 5.1, AMDT 6/26): name, lat, lon, radius |
