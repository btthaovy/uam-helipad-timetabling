# Repurposing Existing Helipads for Scheduled Urban Air Mobility

Two-stage optimization for a scheduled Urban Air Mobility (UAM) service in Seoul:

1. **Vertipad selection** (`stage1_vertipad_selection/`): a multi-objective integer
   program chooses `P` of the ~400 existing helipads, maximizing population coverage
   while minimizing ground risk and acoustic energy at hospitals, subject to a
   minimum separation, a cumulative noise limit and prohibited airspace (RK P73).
   Pareto set by the ε-constraint method (Gurobi).
2. **Timetabling** (`stage2_timetabling/`): on the selected network, a time-expanded
   bi-objective model (max flights, then max distance with `flights >= Z1* - ε`)
   with battery state of charge, turnaround and single-pad capacity, solved in a
   rolling horizon by
   - an exact MILP (Python + Gurobi), used as benchmark, and
   - a Hybrid Genetic Algorithm (C++/OpenMP): indirect chromosome
     `(priority p_k, routing bias b_k)` per eVTOL, decoded by an event-driven
     linear-assignment (Hungarian) decoder, with memetic local search.

## Repository layout

Each stage has its own README with the model, parameters, file formats and
commands: [`stage1_vertipad_selection/README.md`](stage1_vertipad_selection/README.md),
[`stage2_timetabling/README.md`](stage2_timetabling/README.md).

```
stage1_vertipad_selection/
  config.yaml              model parameters and data paths
  run_tables.py            Pareto sweeps: baseline, network size P, source noise level L
  src/                     data preparation, model, epsilon-constraint sweep, plots
  data/                    input data (see "Data sources")
  results/
    summary_tables.csv     max-coverage solution of each scenario
    outputs_20/            P = 20 baseline: Pareto set, network map, Pareto plot,
                           selected vertipads (input of Stage 2)
stage2_timetabling/
  make_distance_matrix.py  Stage-1 selection -> distance matrix (legs >= 10 km)
  seeds.txt                the 60 GA seeds
  hga/                     Hybrid GA (C++17, OpenMP), Makefile
  exact_milp/              rolling-horizon MILP with the epsilon-constraint (Gurobi)
  data/                    distance matrices: 20-vertipad network, 40-vertipad topologies
  results/
    exact_frontier.csv     exact MILP, eps = 0..10
    hga_runs.csv           every HGA run, one row per (run, eps)
    runtimes.csv           wall-clock seconds per run
    best_seed.txt          GA seed with the lowest mean gap to the MILP
    figures/               tables and figures
```

## Requirements

- Python >= 3.10 and the packages in `requirements.txt` (`pip install -r requirements.txt`)
- A Gurobi licence for Stage 1 and the exact MILP
- `g++` with C++17 and OpenMP for the HGA

## Quick start

```bash
# Stage 1: Pareto sweeps (writes stage1_vertipad_selection/results/)
cd stage1_vertipad_selection && python run_tables.py && cd ..

# Stage 2: distance matrix of the selected network
python stage2_timetabling/make_distance_matrix.py \
    stage1_vertipad_selection/results/outputs_20/selected_vertiports_latlon.xlsx \
    stage2_timetabling/data/distance_matrix_20.xlsx

# Stage 2: one HGA run and the exact MILP
make -C stage2_timetabling/hga
GA_SEED=11777 OMP_NUM_THREADS=8 stage2_timetabling/hga/uam_hybrid_ga \
    stage2_timetabling/data/distance_matrix_20.xlsx 20 20     # <matrix> <num eVTOL> <num vertipads> [single eps]
python stage2_timetabling/exact_milp/epsilon_time_expanded.py
```

## Data sources

| File | Source |
|---|---|
| `helipad_data.xlsx` | Seoul heliports, [OurAirports](https://ourairports.com/countries/KR/11/airports.html) |
| `population_density.xlsx`, `hospital_location.csv` | [Seoul Open Data Plaza](https://data.seoul.go.kr/) (hospital file in CP949 encoding; general hospitals and hospitals, codes A and B, are used) |
| `seoul_gu_boundaries.geojson` | [southkorea/seoul-maps](https://github.com/southkorea/seoul-maps) (2015 municipalities) |
| `restricted_zones_P73_2026.xlsx` | Prohibited area RK P73, Korean AIP ENR 5.1, AIRAC AIP AMDT 6/26 (effective 8 July 2026) |

## Notes

- The noise attenuation exponent `n = 2.6` is scenario-based and not calibrated on
  eVTOL measurements; the noise objective is a comparative metric.
- The 40-vertipad topology runs in `results/` were made with an earlier build of
  the HGA.

## Citation

If you use this code or data, please cite (under review):

> T.T.V. Bui, Y. Dou, C. Kwon, Y. Yoon, Y. Zhang. Repurposing Existing Helipads for
> Scheduled Urban Air Mobility: An Optimization Framework for Vertipad Selection and
> Timetable Design. *Transportation Research Board 106th Annual Meeting*,
> Washington, D.C., 2027. **Under review.**

```bibtex
@unpublished{bui2027helipad,
  author = {Bui, Thi Thao Vy and Dou, Yantong and Kwon, Changhyun and Yoon, Yoonjin and Zhang, Yu},
  title  = {Repurposing Existing Helipads for Scheduled Urban Air Mobility: An Optimization
            Framework for Vertipad Selection and Timetable Design},
  note   = {Transportation Research Board 106th Annual Meeting, Washington, D.C. Under review},
  year   = {2027}
}
```
