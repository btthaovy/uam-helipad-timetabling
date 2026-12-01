"""Epsilon-constraint sweep to trace the Pareto
front of (max demand coverage, min ground risk, min noise exposure).

For each (eps2, eps3) pair on a grid spanning the feasible range of f2 and f3,
solve: max f1(y) s.t. all model constraints, sum R_j x_j <= eps2, sum C_j x_j <= eps3.
Collect all feasible solutions, then keep only the non-dominated ones.
"""
import itertools

import numpy as np

from model import solve, add_cumulative_noise_constraints
import gurobipy as gp
from gurobipy import GRB


def _extreme_value(md, coeff, sense, time_limit, mip_gap):
    """Solve max/min sum(coeff[j] * x[j]) s.t. only the budget, separation,
    restricted-site/noise-limit and binary constraints — used to find
    the feasible range of f2 (R_j) or f3 (C_j) before sweeping epsilon.
    """
    nJ = len(coeff)
    m = gp.Model("extreme")
    m.Params.OutputFlag = 0
    m.Params.TimeLimit = time_limit
    m.Params.MIPGap = mip_gap
    x = m.addVars(nJ, vtype=GRB.BINARY, name="x")
    for j in np.where(md.forced_zero)[0]:
        x[j].ub = 0
    m.addConstr(gp.quicksum(x[j] for j in range(nJ)) == md.P)
    for j, jp in md.jj_pairs:
        m.addConstr(x[j] + x[jp] <= 1)
    add_cumulative_noise_constraints(m, x, md)
    m.setObjective(gp.quicksum(float(coeff[j]) * x[j] for j in range(nJ)),
                   GRB.MAXIMIZE if sense == "max" else GRB.MINIMIZE)
    m.optimize()
    if m.SolCount == 0:
        raise RuntimeError("Base feasibility problem (budget + separation) is infeasible — "
                            "check P against the number of eligible (non-restricted, noise-ok) helipads.")
    return m.ObjVal


def feasible_ranges(md, time_limit=60, mip_gap=1e-4):
    r_min = _extreme_value(md, md.R_j, "min", time_limit, mip_gap)
    r_max = _extreme_value(md, md.R_j, "max", time_limit, mip_gap)
    c_min = _extreme_value(md, md.C_j, "min", time_limit, mip_gap)
    c_max = _extreme_value(md, md.C_j, "max", time_limit, mip_gap)
    return {"R_min": r_min, "R_max": r_max, "C_min": c_min, "C_max": c_max}


def is_dominated(sol, others):
    """sol dominated if some other solution is >= on f1, <= on f2, <= on f3,
    with at least one strict improvement."""
    for o in others:
        if o is sol:
            continue
        ge_f1 = o["f1_coverage"] >= sol["f1_coverage"]
        le_f2 = o["f2_risk"] <= sol["f2_risk"]
        le_f3 = o["f3_noise"] <= sol["f3_noise"]
        strictly_better = (
            o["f1_coverage"] > sol["f1_coverage"]
            or o["f2_risk"] < sol["f2_risk"]
            or o["f3_noise"] < sol["f3_noise"]
        )
        if ge_f1 and le_f2 and le_f3 and strictly_better:
            return True
    return False


def run_pareto_sweep(md, n_eps2=6, n_eps3=6, time_limit=120, mip_gap=1e-4, verbose=True):
    ranges = feasible_ranges(md, time_limit=max(30, time_limit // 2), mip_gap=mip_gap)
    if verbose:
        print(f"Ground risk (f2) feasible range: [{ranges['R_min']:.1f}, {ranges['R_max']:.1f}]")
        print(f"Noise (f3) feasible range:       [{ranges['C_min']:.3e}, {ranges['C_max']:.3e}]")

    eps2_grid = np.linspace(ranges["R_min"], ranges["R_max"], n_eps2)
    # f3 is an acoustic energy, so its epsilon levels are spaced geometrically
    # (equal ratios, i.e. equal steps on the decibel scale).
    eps3_grid = np.geomspace(ranges["C_min"], ranges["C_max"], n_eps3)

    # f1 is monotone non-decreasing in eps2/eps3 (a looser box can only add
    # feasible x's), so once some (eps2, eps3) reaches the unconstrained best
    # coverage f1_max, every (eps2', eps3') >= it elementwise is provably
    # capped at the same f1_max too — skip solving those and reuse the
    # already-found solution instead. Saves the most solves on large grids
    # (e.g. 20x20) where much of the sweep sits past the point coverage maxes
    # out. Note: this accepts whichever tied-optimal x Gurobi happens to
    # return at the first maxed-out point — like the rest of this grid sweep,
    # it isn't a guaranteed-exhaustive enumeration of every f1=f1_max solution.
    unconstrained = solve(md, time_limit=time_limit, mip_gap=mip_gap, log=False)
    f1_max = unconstrained["f1_coverage"] if unconstrained["feasible"] else None

    all_solutions = []
    seen_xhash = set()
    maxed_points = []
    n_pruned = 0
    n_total = n_eps2 * n_eps3
    for k, (eps2, eps3) in enumerate(itertools.product(eps2_grid, eps3_grid)):
        if f1_max is not None and any(e2 <= eps2 and e3 <= eps3 for e2, e3 in maxed_points):
            n_pruned += 1
            if verbose:
                print(f"[{k+1}/{n_total}] eps2={eps2:.0f} eps3={eps3:.3e} -> PRUNED (already at max coverage)")
            continue
        result = solve(md, eps2=eps2, eps3=eps3, time_limit=time_limit, mip_gap=mip_gap, log=False)
        if verbose:
            tag = "OK" if result["feasible"] else "INFEASIBLE"
            print(f"[{k+1}/{n_total}] eps2={eps2:.0f} eps3={eps3:.3e} -> {tag}")
        if not result["feasible"]:
            continue
        if f1_max is not None and result["f1_coverage"] >= f1_max - 1e-6:
            maxed_points.append((eps2, eps3))
        xh = result["x"].tobytes()
        if xh in seen_xhash:
            continue
        seen_xhash.add(xh)
        result["eps2"], result["eps3"] = eps2, eps3
        all_solutions.append(result)

    if verbose and n_pruned:
        print(f"Pruned {n_pruned}/{n_total} solve(s) already dominated by a max-coverage point.")

    pareto = [s for s in all_solutions if not is_dominated(s, all_solutions)]
    pareto.sort(key=lambda s: (-s["f1_coverage"], s["f2_risk"], s["f3_noise"]))
    return pareto, all_solutions, ranges
