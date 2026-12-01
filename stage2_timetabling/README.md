# Stage 2: timetabling

Fleet timetable on the 20-vertipad network selected in Stage 1, over a 16-hour
day, solved in a rolling horizon by an exact MILP (benchmark) and by a Hybrid
Genetic Algorithm (HGA).

## Model

Time-expanded network with 1-minute steps. Decision `x_ijtk = 1` if eVTOL `k`
takes arc `(i, j, t)` (flight if `i != j`, holding/charging if `i = j`).

- Objectives: max flights `Z1`, then max total distance `Z2` subject to
  `Z1 >= Z1* - ε` (ε-constraint, ε = 0..10), applied in every window.
- Constraints: flow conservation; state of charge (−8 % per take-off + landing,
  −1.6 %/km cruise, +3.3 %/min when idle); landing reserve `>= 15 %`; take-off
  SoC `>= 50 %` (HGA only; the exact MILP has no take-off floor); 20-minute
  turnaround; one aircraft per pad at a time.
- Rolling horizon: window `W = 120` min, commit the first `Δt = 60` min, carry
  over aircraft positions, ready times, SoC and pad occupancy (16 windows).
- Only legs of at least 10 km are flight arcs.

## HGA

- Chromosome: two genes in `[0, 1]` per eVTOL, priority `p_k` and routing bias `b_k`.
- Decoder: at every minute, idle eVTOLs are assigned to destinations with a free
  pad by the Hungarian algorithm, cost `c_kj = (1 − 2 b_k) d_ij − p_k M`; options
  that break the SoC limits are excluded, so every schedule is feasible.
- Fitness: lexicographic (flights, then distance), as the ε-constraint.
- Search: seeded population (short-haul, long-haul, neutral), tournament
  selection, arithmetic crossover, Gaussian mutation, 10 % elitism, hill-climbing
  on the best individual, targeted mutation (`BoostStayPut`) when the flight
  threshold is not met, early stop after 70 generations without improvement.

Parameters are constants at the top of `hga/uam_hybrid_ga.cpp`: population 120, 150 generations, crossover 0.9, mutation 0.25
(σ = 0.05), tournament 4, 50 local-search iterations.

## Files

| File | Content |
|---|---|
| `make_distance_matrix.py` | Stage-1 selection -> `data/distance_matrix_20.xlsx` (Haversine, legs < 10 km removed) |
| `hga/` | HGA in C++17 with OpenMP (`uam_hybrid_ga.cpp`; `xlsx_io.h` + `miniz` read/write .xlsx; `svg_chart.h` draws the frontier) |
| `exact_milp/epsilon_time_expanded.py` | rolling-horizon MILP with Gurobi, one subprocess per ε |
| `seeds.txt` | the 60 GA seeds of the HGA vs. MILP comparison |

## Running

```bash
make -C hga                                   # builds hga/uam_hybrid_ga
# HGA: <matrix> <num eVTOL> <num vertipads> [single ε]
GA_SEED=11777 OMP_NUM_THREADS=8 hga/uam_hybrid_ga data/distance_matrix_20.xlsx 20 20
# exact MILP, ε = 0..10 (needs Gurobi)
python exact_milp/epsilon_time_expanded.py
```

Run each experiment in its own folder: the programs write to the current directory.

HGA environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `GA_SEED` | 12345 | GA random seed |
| `INIT_MODE` | `sequential` | initial positions: `sequential` (eVTOL i at vertipad i), `stride`, `random`, `manual` |
| `INIT_SEED` | 777 | seed for `INIT_MODE=random` |
| `INIT_MANUAL_NODES` | | comma-separated helipad ids for `INIT_MODE=manual` |
| `OMP_NUM_THREADS`, `EPS_THREADS`, `DECODE_THREADS` | | threads: total, over ε, inside the decoder |

Each HGA run writes, in the current directory, `Pareto_Frontier_UAM_GA.csv`
(`eps, flights, dist_km, is_pareto`), `Pareto_Frontier_UAM_GA.svg` and one
schedule per ε, `UAM_Schedule_GA_Epsilon_<eps>.xlsx` (aircraft, from, to,
departure, landing, ready time, SoC at take-off/landing/ready, distance).
The results are the same for any number of threads.

The exact MILP reads `DIST_MATRIX` and `NUM_AC` (defaults: the 20-vertipad
matrix, 20 eVTOL) and writes `epsilon_results/result_eps_<eps>.json`, one
schedule per ε (`UAM_Schedule_Epsilon_<eps>.xlsx`) and the frontier plot
`Pareto_Frontier_UAM_Epsilon.png` to the current directory.

## Experiments and results

| Experiment | Settings | Runs in `hga_runs.csv` |
|---|---|---|
| Exact MILP | `exact_milp/epsilon_time_expanded.py`, 20 eVTOL | `exact_frontier.csv` |
| HGA, 60 seeds | `GA_SEED=<seed from seeds.txt>`, `data/distance_matrix_20.xlsx 20 20` | `20nodes_new_seed<seed>` |
| Fleet size | `GA_SEED=12345`, `data/distance_matrix_20.xlsx <n> 20`, n = 10, 12, 15, 18 | `20nodes_new_<n>veh` (20 = `20nodes_new_seed12345`) |
| 40-vertipad topologies | `GA_SEED=12345`, `data/scenario_*.xlsx 40 40` | `scenario_B_inter_40` (clustered), `scenario_C_random_40_2`, `scenario_C_random_40_3` |
| Initial positions | `GA_SEED=11777`, `data/distance_matrix_20.xlsx 10 20`; sequential (default), `INIT_MODE=random INIT_SEED=1..10`, `INIT_MODE=manual INIT_MANUAL_NODES=357,35,22,361,287,195,134,280,294,9` (cluster-based) | `initpos_best_seed/20nodes_new_10veh`, `.../20nodes_10veh_random<1-10>`, `.../20nodes_10veh_cluster` |

| File in `results/` | Content |
|---|---|
| `exact_frontier.csv` | MILP: `eps, flights, dist_km, is_pareto` |
| `hga_runs.csv` | HGA: `run, eps, flights, dist_km, is_pareto` (79 runs x 11 ε) |
| `runtimes.csv` | wall-clock seconds (`run, elapsed_s`); MILP 19,260 s for all ε |
| `best_seed.txt` | seed with the lowest mean distance gap to the MILP (11777) |
| `figures/table_combined_results.tex` | HGA vs. exact MILP per ε (LaTeX table) |
| `figures/table_exact_milp.csv`, `table_hga_stats.csv`, `table_bestseed_vs_exact_gap.csv` | MILP, HGA mean ± std over seeds, best seed and gap |
| `figures/table_seed_gap.csv` | mean gap of every seed (choice of the best seed) |
| `figures/table_initpos_sensitivity.csv` | flights and distance per ε: mean/min/max over the 10 random starts, sequential and cluster-based starts |
| `figures/fig12_best_seed_vs_exact.png` | frontiers of the best HGA seed and the exact MILP |
| `figures/fig_scenario_pareto.png` | normalized frontiers of the three 40-vertipad topologies |
| `figures/fig10_fleet_row_a4.png` | flights, distance, km per flight and flights per vehicle vs. fleet size |
| `figures/fig_initpos_stability.png` | flights and distance vs. ε for sequential, random and cluster-based starts |

## Data (`data/`)

| File | Content |
|---|---|
| `distance_matrix_20.xlsx` | 20 x 20 km, rows/columns = helipad id, empty below 10 km |
| `scenario_B_inter_40.xlsx` | 40 vertipads, clustered selection |
| `scenario_C_random_40_2.xlsx`, `scenario_C_random_40_3.xlsx` | 40 vertipads, random selection |
