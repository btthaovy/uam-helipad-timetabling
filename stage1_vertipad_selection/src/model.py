"""Gurobi MILP for the risk & noise-aware vertiport location problem
(see vertiport_location.pdf, sections 2-3, 6-7).

Noise is handled on an energy basis, since decibel levels cannot be added
directly: each level N_jk is converted to acoustic energy E_jk = 10^(N_jk/10),
which is additive across sources at one receptor and stays linear in x_j.

Noise constraint: the cumulative level at every receptor k from all selected
vertiports must not exceed N_max, i.e.  sum_j E_jk x_j <= 10^(N_max/10).
A helipad whose own level already exceeds N_max at some k can never be
selected, so it is also fixed to x_j = 0 (a valid bound, kept for speed).

Noise objective: f3 = sum_j C_j x_j with C_j = sum_k E_jk, the total acoustic
energy received at all receptors from the selected vertiports.
"""
from dataclasses import dataclass

import numpy as np
import gurobipy as gp
from gurobipy import GRB


@dataclass
class ModelData:
    w: np.ndarray          # (nI,) demand weight per grid node
    a_ij: np.ndarray       # (nI, nJ) coverage indicator
    R_j: np.ndarray        # (nJ,) ground risk per helipad
    C_j: np.ndarray        # (nJ,) total acoustic energy per helipad (sum_k 10^(N_jk/10))
    forced_zero: np.ndarray  # (nJ,) bool — restricted OR violates N_max for some k
    noise_rows: list       # cumulative-noise constraints: (js, coefs) per receptor that can bind
    jj_pairs: list         # list of (j, j') index pairs with d_jj' < D_min
    P: int


def build_model_data(prep, cfg):
    helipad_df = prep["helipad_df"]
    grid_df = prep["grid_df"]
    a_ij = prep["a_ij"]
    R_j = prep["R_j"]
    N_jk = prep["N_jk"]
    d_jjp = prep["d_jjp"]

    nJ = len(helipad_df)
    N_max = cfg["model"]["N_max_dBA"]
    P = cfg["model"]["P"]
    C_j = (10 ** (N_jk / 10)).sum(axis=1) if N_jk.shape[1] > 0 else np.zeros(nJ)
    noise_violation = (N_jk.max(axis=1) > N_max) if N_jk.shape[1] > 0 else np.zeros(nJ, dtype=bool)
    forced_zero = helipad_df["restricted"].to_numpy() | noise_violation

    # Cumulative-noise rows, normalised so the right-hand side is 1:
    # sum_j 10^((N_jk - N_max)/10) x_j <= 1. A receptor is skipped when even
    # its P loudest eligible helipads together stay below N_max.
    eligible = np.where(~forced_zero)[0]
    noise_rows = []
    for k in range(N_jk.shape[1]):
        coefs = 10 ** ((N_jk[eligible, k] - N_max) / 10)
        if np.sort(coefs)[-P:].sum() > 1.0:
            noise_rows.append((eligible, coefs))

    D_min = cfg["model"]["D_min_km"]
    iu, ju = np.triu_indices(nJ, k=1)
    close_mask = d_jjp[iu, ju] < D_min
    jj_pairs = list(zip(iu[close_mask].tolist(), ju[close_mask].tolist()))

    return ModelData(
        w=grid_df["w"].to_numpy(),
        a_ij=a_ij,
        R_j=R_j,
        C_j=C_j,
        forced_zero=forced_zero,
        noise_rows=noise_rows,
        jj_pairs=jj_pairs,
        P=cfg["model"]["P"],
    )


def add_cumulative_noise_constraints(m, x, md: ModelData):
    """Cumulative level at each receptor from all selected vertiports <= N_max."""
    for k, (js, coefs) in enumerate(md.noise_rows):
        m.addConstr(gp.quicksum(float(c) * x[int(j)] for j, c in zip(js, coefs)) <= 1.0, name=f"noise_{k}")


def build_gurobi_model(md: ModelData, eps2=None, eps3=None, time_limit=120, mip_gap=1e-4, log=False):
    nI, nJ = md.a_ij.shape
    m = gp.Model("vertiport_location")
    m.Params.OutputFlag = 1 if log else 0
    m.Params.TimeLimit = time_limit
    m.Params.MIPGap = mip_gap

    x = m.addVars(nJ, vtype=GRB.BINARY, name="x")
    y = m.addVars(nI, vtype=GRB.BINARY, name="y")

    for j in np.where(md.forced_zero)[0]:
        x[j].ub = 0

    # budget: exactly P vertipads
    m.addConstr(gp.quicksum(x[j] for j in range(nJ)) == md.P, name="budget")

    # coverage: y_i <= sum_j a_ij x_j  (only over j's that actually cover i)
    cover_lists = [np.where(md.a_ij[i] == 1)[0] for i in range(nI)]
    for i, js in enumerate(cover_lists):
        if len(js) == 0:
            y[i].ub = 0
        else:
            m.addConstr(y[i] <= gp.quicksum(x[int(j)] for j in js), name=f"cover_{i}")

    # minimum separation between selected vertiports
    for j, jp in md.jj_pairs:
        m.addConstr(x[j] + x[jp] <= 1, name=f"sep_{j}_{jp}")

    # cumulative noise limit at each noise-sensitive location
    add_cumulative_noise_constraints(m, x, md)

    # epsilon-constraint bounds on ground risk / noise objectives
    if eps2 is not None:
        m.addConstr(gp.quicksum(md.R_j[j] * x[j] for j in range(nJ)) <= eps2, name="eps_risk")
    if eps3 is not None:
        m.addConstr(gp.quicksum(md.C_j[j] * x[j] for j in range(nJ)) <= eps3, name="eps_noise")

    # objective: maximize demand coverage
    m.setObjective(gp.quicksum(md.w[i] * y[i] for i in range(nI)), GRB.MAXIMIZE)

    return m, x, y


def solve(md: ModelData, eps2=None, eps3=None, time_limit=120, mip_gap=1e-4, log=False):
    m, x, y = build_gurobi_model(md, eps2=eps2, eps3=eps3, time_limit=time_limit, mip_gap=mip_gap, log=log)
    m.optimize()

    if m.SolCount == 0:
        return {"status": m.Status, "feasible": False}

    x_val = np.array([x[j].X for j in range(len(md.R_j))]).round().astype(int)
    y_val = np.array([y[i].X for i in range(len(md.w))]).round().astype(int)

    f1 = float(np.dot(md.w, y_val))
    f2 = float(np.dot(md.R_j, x_val))
    f3 = float(np.dot(md.C_j, x_val))

    return {
        "status": m.Status,
        "feasible": True,
        "x": x_val,
        "y": y_val,
        "f1_coverage": f1,
        "f2_risk": f2,
        "f3_noise": f3,
        "mip_gap": m.MIPGap,
        "runtime": m.Runtime,
    }
