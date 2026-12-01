"""Exact rolling-horizon MILP for UAM timetabling with the epsilon-constraint.

For every window of the rolling horizon, a time-expanded MILP is solved in two
phases (Gurobi):
    Phase 1: maximize the number of flights -> z1*
    Phase 2: maximize the total distance s.t. flights >= z1* - epsilon
Flights departing in the first STEP_SIZE minutes are committed; aircraft states
and pad occupancy are carried over to the next window.

Each epsilon runs in its own subprocess (the memory of the Gurobi models is
released when the process ends) and writes
    epsilon_results/result_eps_<eps>.json   flights and distance
    UAM_Schedule_Epsilon_<eps>.xlsx         committed schedule
The main process collects the results and draws the Pareto frontier
(Pareto_Frontier_UAM_Epsilon.png). Everything is written to the current directory.

Environment variables:
    DIST_MATRIX   distance matrix .xlsx (default: ../data/distance_matrix_20.xlsx)
    NUM_AC        number of eVTOLs (default: 20)

Usage:
    python epsilon_time_expanded.py                 # epsilon = 0..10
    python epsilon_time_expanded.py --epsilon 3     # one epsilon only (worker mode)
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time

import gurobipy as gp
import matplotlib.pyplot as plt
import pandas as pd
from gurobipy import GRB

# ==========================================
# GLOBAL PARAMETERS
# ==========================================
HORIZON_MINUTES = 960  # 16-hour operating day
WINDOW_SIZE = 120      # look-ahead window (min)
STEP_SIZE = 60         # commitment step (min)
TIME_STEP = 1          # time discretization (min)

SIGMA_OFF, SIGMA_LAND, SIGMA_TURN = 1, 2, 20  # take-off, landing, turnaround (min)
VELOCITY_KM_MIN = 2.5
PAD_CAPACITY = 1

# Note: this MILP has no take-off SoC floor; the HGA decoder uses SOC_MIN = 50 %.
SOC_LAND_MIN = 15.0   # minimum SoC on landing (%)
SOC_MAX      = 100.0
S_RATE       = 3.3    # charging rate (%/min)
MAX_ENERGY   = 85.0   # legs needing more energy are not arcs
E_VTL, E_CRUISE = 8.0, 1.6  # take-off + landing (%), cruise (%/km)

EPSILON_LIST = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
RESULTS_DIR = "epsilon_results"


class UAMWindowSolver:
    """Two-phase MILP of one rolling-horizon window."""

    def __init__(self, dist_df, V, A, K, window_start, window_end, initial_states, pad_occupations=None):
        self.dist_df = dist_df
        self.V, self.A, self.K = V, A, K
        self.window_start = window_start
        self.window_end = min(window_end, HORIZON_MINUTES)
        self.initial_states = initial_states
        # (pad, land_t, ready_t) of flights committed in earlier windows
        self.pad_occupations = pad_occupations or []

        self.T = list(range(self.window_start, self.window_end + 1, TIME_STEP))
        self.T_set = set(self.T)

    def _round_to_grid(self, t):
        if t <= self.window_start:
            return self.window_start
        delta = t - self.window_start
        return self.window_start + math.ceil(delta / TIME_STEP) * TIME_STEP

    def get_arc_params(self, i, j):
        """Energy, flight time and distance of leg i -> j (None if no arc)."""
        try:
            dist = float(self.dist_df.loc[i, j])
            if math.isnan(dist):
                return None, None, None
            f_time = SIGMA_OFF + math.ceil(dist / VELOCITY_KM_MIN) + SIGMA_LAND
            e = E_VTL + E_CRUISE * dist
            return e, int(f_time), dist
        except Exception:
            return None, None, None

    def build_network(self):
        """Time-expanded nodes NT = (i, t) and arcs AT = (i, j, t)."""
        self.arc_data = {}
        for (i, j) in self.A:
            e, ft, dist = self.get_arc_params(i, j)
            if e is None or e > MAX_ENERGY:
                continue
            total = ft + SIGMA_TURN
            duration = math.ceil(total / TIME_STEP) * TIME_STEP
            self.arc_data[(i, j)] = (e, ft, dist, duration)

        for i in self.V:
            self.arc_data[(i, i)] = (0.0, 0, 0.0, TIME_STEP)  # hold / charge

        NT = [(i, t) for i in self.V for t in self.T]
        AT = []
        for (i, j), (e, ft, dist, dur) in self.arc_data.items():
            for t in self.T:
                t_next = t + dur
                if t_next <= self.window_end and t_next in self.T_set:
                    AT.append((i, j, t))
        return NT, AT

    def solve(self, epsilon=0):
        """Returns (x, soc, z1_star, phase-2 objective) or None if infeasible."""
        NT, AT = self.build_network()
        if not AT:
            return None

        m = gp.Model()
        m.Params.OutputFlag = 0

        x = m.addVars(AT, self.K, vtype=GRB.BINARY, name="x")
        soc = m.addVars(NT, self.K, lb=0, ub=SOC_MAX, name="soc")

        # Objectives
        flights_expr = gp.quicksum(x[i, j, t, k] for (i, j, t) in AT if i != j for k in self.K)
        distance_expr = gp.quicksum(x[i, j, t, k] * self.arc_data[(i, j)][2] for (i, j, t) in AT if i != j for k in self.K)

        # Outgoing / incoming arcs of every time-expanded node
        out_arcs = {(i, t): [] for (i, t) in NT}
        in_arcs = {(i, t): [] for (i, t) in NT}
        for (i, j, t) in AT:
            _, _, _, dur = self.arc_data[(i, j)]
            t_next = t + dur
            out_arcs[(i, t)].append((i, j, t))
            if (j, t_next) in in_arcs:
                in_arcs[(j, t_next)].append((i, j, t))

        # Constraint 1: initial state
        init_node_time = {}
        for k in self.K:
            st = self.initial_states[k]
            t_init = self._round_to_grid(st['time'])
            if t_init < self.window_start:
                t_init = self.window_start
            if t_init > self.window_end:
                continue
            init_node_time[k] = (st['node'], t_init)
            if (st['node'], t_init) in soc:
                m.addConstr(soc[st['node'], t_init, k] == st['soc'])

        # Constraint 2: flow conservation
        for k in self.K:
            src = init_node_time.get(k, None)
            for (i, t) in NT:
                out_sum = gp.quicksum(x[ai, aj, at, k] for (ai, aj, at) in out_arcs[(i, t)])
                in_sum = gp.quicksum(x[ai, aj, at, k] for (ai, aj, at) in in_arcs[(i, t)])
                if src is not None and (i, t) == src:
                    m.addConstr(out_sum == 1)
                elif t == self.window_end:
                    pass
                else:
                    m.addConstr(out_sum == in_sum)

        # Constraint 3: state of charge (holding/charging and flights)
        M_big = 200.0
        for (i, j, t) in AT:
            e, ft, dist, dur = self.arc_data[(i, j)]
            t_next = t + dur
            if i == j:
                charge_time = dur
                for k in self.K:
                    if (j, t_next, k) in soc:
                        m.addConstr(soc[j, t_next, k] <= soc[i, t, k] + S_RATE * charge_time + M_big * (1 - x[i, j, t, k]))
            else:
                charge_time = max(0, dur - ft)
                for k in self.K:
                    m.addConstr(soc[i, t, k] >= (SOC_LAND_MIN + e) - M_big * (1 - x[i, j, t, k]))
                    if (j, t_next, k) in soc:
                        m.addConstr(soc[j, t_next, k] <= soc[i, t, k] - e + S_RATE * charge_time + M_big * (1 - x[i, j, t, k]))

        # Constraint 4: pad capacity
        AT_set = set(AT)

        # Background occupancy: aircraft committed in earlier windows that are
        # still in turnaround at time t of this window
        bg_occ = {}
        for (pad, land_t, ready_t) in self.pad_occupations:
            for t in self.T:
                if land_t <= t < ready_t:
                    bg_occ[(pad, t)] = bg_occ.get((pad, t), 0) + 1

        for i in self.V:
            for t in self.T:
                if t == self.window_end:
                    continue
                bg = bg_occ.get((i, t), 0)
                available = PAD_CAPACITY - bg
                terms = []
                if (i, i, t) in AT_set:
                    terms.extend([x[i, i, t, k] for k in self.K])

                for (orig, dest), (e, ft, dist, dur) in self.arc_data.items():
                    if dest != i or orig == dest:
                        continue
                    t_dep_min = t - dur + 1
                    t_dep_max = t - ft
                    for t_dep in self.T:
                        if t_dep < t_dep_min:
                            continue
                        if t_dep > t_dep_max:
                            break
                        if (orig, dest, t_dep) in AT_set:
                            terms.extend([x[orig, dest, t_dep, k] for k in self.K])

                if available <= 0:
                    # pad fully taken by carry-over: no new arc may use it
                    if terms:
                        m.addConstr(gp.quicksum(terms) == 0)
                elif terms:
                    m.addConstr(gp.quicksum(terms) <= available)

        # Phase 1: maximize flights (Z1)
        m.setObjective(flights_expr, GRB.MAXIMIZE)
        m.optimize()

        if m.Status not in [GRB.OPTIMAL, GRB.SUBOPTIMAL] or m.SolCount == 0:
            m.dispose()
            return None

        z1_star = m.ObjVal
        fallback_x = m.getAttr('X', x)
        fallback_soc = m.getAttr('X', soc)

        # Phase 2: maximize distance (Z2) s.t. flights >= z1* - epsilon
        m.addConstr(flights_expr >= z1_star - epsilon, name="epsilon_cut")
        m.setObjective(distance_expr, GRB.MAXIMIZE)
        m.optimize()

        if m.Status in [GRB.OPTIMAL, GRB.SUBOPTIMAL] and m.SolCount > 0:
            result_x = m.getAttr('X', x)
            result_soc = m.getAttr('X', soc)
            obj_phase2 = m.ObjVal
            m.dispose()
            return result_x, result_soc, z1_star, obj_phase2

        # phase 2 failed: keep the phase-1 solution
        m.dispose()
        return fallback_x, fallback_soc, z1_star, None


class RollingHorizonUAM:
    """Rolling horizon over the operating day for one epsilon."""

    def __init__(self, path, num_ac=10):
        df = pd.read_excel(path, index_col=0)
        df.index, df.columns = df.index.map(str), df.columns.map(str)
        self.dist_df = df
        self.V = list(df.index)
        self.A = [(i, j) for i in self.V for j in self.V if i != j and pd.notnull(df.loc[i, j])]
        self.K = [f"AC_{i+1}" for i in range(num_ac)]

    def run(self, epsilon=0):
        """Returns (total flights, total distance) and writes the schedule."""
        # sequential start: AC_i at vertipad i, full battery
        self.states = {
            k: {'node': self.V[i % len(self.V)], 'time': 0, 'soc': 100.0}
            for i, k in enumerate(self.K)
        }
        self.history = []

        t_curr = 0
        carry_over = []  # pad occupations of flights committed in the previous window

        while t_curr < HORIZON_MINUTES:
            solver = UAMWindowSolver(
                self.dist_df, self.V, self.A, self.K,
                t_curr, t_curr + WINDOW_SIZE, self.states,
                pad_occupations=carry_over
            )
            res = solver.solve(epsilon=epsilon)

            if res:
                x_v, s_v, z1_star, obj_phase2 = res
                cutoff = t_curr + STEP_SIZE

                flights_window = sum(1 for (i, j, t, k), v in x_v.items() if v > 0.5 and i != j)
                flights_commit = sum(1 for (i, j, t, k), v in x_v.items()
                                     if v > 0.5 and i != j and t < cutoff)
                obj_str = f"{obj_phase2:.2f}" if obj_phase2 is not None else "N/A"
                print(f"  [window {t_curr}] z1*={z1_star:.0f}  phase-2 distance={obj_str}  "
                      f"flights={flights_window}  committed={flights_commit}")

                # record committed flights and the turnarounds that run into the next window
                new_carry_over = []
                for (i, j, t, k), var in x_v.items():
                    if var > 0.5 and i != j and t < cutoff:
                        e, ft, dist, dur = solver.arc_data[(i, j)]
                        tl = t + ft
                        tr = t + dur
                        self.history.append({
                            'AC': k, 'From': i, 'To': j, 'Dep': t, 'Land': tl, 'Ready': tr,
                            'SOC_Takeoff': round(s_v[i, t, k], 2),
                            'SOC_Landing': round(s_v[i, t, k] - e, 2),
                            'SOC_Ready': round(s_v[j, tr, k], 2) if (j, tr, k) in s_v else 0,
                            'Dist_km': dist
                        })
                        if tr > cutoff:
                            new_carry_over.append((j, tl, tr))

                # state of every aircraft at the cutoff
                for k in self.K:
                    found = False
                    for (i, j, t, k_idx), var in x_v.items():
                        if k_idx == k and var > 0.5 and i != j:
                            e, ft, dist, dur = solver.arc_data[(i, j)]
                            tr = t + dur
                            if t < cutoff <= tr:
                                self.states[k] = {'node': j, 'time': tr, 'soc': s_v[j, tr, k] if (j, tr, k) in s_v else 100.0}
                                found = True
                                break
                    if not found:
                        for (i, j, t, k_idx), var in x_v.items():
                            if k_idx == k and var > 0.5 and i == j:
                                te = t + TIME_STEP
                                if t < cutoff <= te:
                                    self.states[k] = {'node': i, 'time': cutoff, 'soc': min(SOC_MAX, s_v[i, t, k] + (cutoff - t) * S_RATE)}
                                    found = True
                                    break
                    if not found:
                        self.states[k]['time'] = max(self.states[k]['time'], cutoff)
                        self.states[k]['soc'] = min(SOC_MAX, self.states[k]['soc'] + STEP_SIZE * S_RATE)
                carry_over = new_carry_over
            else:
                carry_over = []
                for k in self.K:
                    self.states[k]['time'] += STEP_SIZE
                    self.states[k]['soc'] = min(SOC_MAX, self.states[k]['soc'] + STEP_SIZE * S_RATE)

            t_curr += STEP_SIZE

        df_out = pd.DataFrame(self.history)
        total_flights = len(df_out)
        total_dist = df_out['Dist_km'].sum() if not df_out.empty else 0

        if not df_out.empty:
            out_path = f"UAM_Schedule_Epsilon_{epsilon}.xlsx"
            df_out.to_excel(out_path, index=False)
            print(f"  -> schedule saved to {out_path}")

        return total_flights, total_dist


def _eps_tag(e):
    """Epsilon label for file names (0 and 0.0 give the same name)."""
    e = float(e)
    return str(int(e)) if e.is_integer() else str(e)


def plot_pareto(results, out_path="Pareto_Frontier_UAM_Epsilon.png"):
    """results: list of (flights, distance, epsilon)."""
    # non-dominated points: flights descending, keep a point if its distance is larger
    results = sorted(results, key=lambda r: (r[0], r[1]), reverse=True)
    pareto, best = [], -1.0
    for r in results:
        if r[1] > best:
            pareto.append(r)
            best = r[1]
    pareto.sort(key=lambda r: r[0])
    print(f"\n{len(results)} epsilon values, {len(pareto)} Pareto points")

    plt.figure(figsize=(10, 6))
    plt.scatter([r[0] for r in results], [r[1] for r in results],
                color='gray', alpha=0.5, s=60, label='Dominated Solutions')
    plt.plot([r[0] for r in pareto], [r[1] for r in pareto], marker='o', linestyle='-', color='red',
             mfc='red', mec='darkred', markersize=8, label='Pareto Frontier')
    pareto_set = {(r[0], r[1]) for r in pareto}
    for f, d, eps in results:
        on_front = (f, d) in pareto_set
        plt.annotate(f"$\\epsilon$={eps}", (f, d), textcoords="offset points", xytext=(0, 10), ha='center',
                     fontsize=10, fontweight='bold' if on_front else 'normal',
                     color='darkred' if on_front else 'dimgray')
    plt.title('Pareto Frontier: Total Flights vs. Total Distance\n(Epsilon-Constraint Method)', fontsize=14, pad=15)
    plt.xlabel('Total Number of Flights (Maximize)', fontsize=12)
    plt.ylabel('Total Distance Flown in km (Maximize)', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.4)
    plt.legend(loc='lower left')
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    print(f"Pareto plot saved to {out_path}")


if __name__ == "__main__":
    repo_data = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
    file_path = os.environ.get("DIST_MATRIX", os.path.join(repo_data, "distance_matrix_20.xlsx"))
    num_ac = int(os.environ.get("NUM_AC", "20"))

    parser = argparse.ArgumentParser()
    parser.add_argument("--epsilon", type=float, default=None,
                        help="Worker mode: run this single epsilon, save the result as JSON and exit.")
    args = parser.parse_args()

    # Worker: one epsilon in its own process
    if args.epsilon is not None:
        os.makedirs(RESULTS_DIR, exist_ok=True)
        app = RollingHorizonUAM(file_path, num_ac=num_ac)
        flights, distance = app.run(epsilon=args.epsilon)
        out_json = os.path.join(RESULTS_DIR, f"result_eps_{_eps_tag(args.epsilon)}.json")
        with open(out_json, "w") as f:
            json.dump({"epsilon": args.epsilon, "flights": flights, "distance": distance}, f)
        print(f"  [worker eps={args.epsilon}] {flights} flights | {distance:.2f} km -> {out_json}")
        sys.exit(0)

    # Orchestrator: one subprocess per epsilon
    run_start_time = time.time()
    results = []
    print("=== Epsilon-constraint sweep (one process per epsilon) ===")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    for eps in EPSILON_LIST:
        print(f"\n--- epsilon = {eps} ---")
        subprocess.run([sys.executable, os.path.abspath(__file__), "--epsilon", str(eps)], check=True)
        with open(os.path.join(RESULTS_DIR, f"result_eps_{_eps_tag(eps)}.json")) as f:
            res = json.load(f)
        print(f"  {res['flights']} flights | total distance {res['distance']:.2f} km")
        results.append((res["flights"], res["distance"], eps))

    plot_pareto(results)
    print(f"Total runtime: {time.time() - run_start_time:.2f} s")
