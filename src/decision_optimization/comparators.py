from dataclasses import replace

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import lil_matrix

from .graph_closure import build
from .problem import TOL, Solution, checked


def shared(p):
    feasible = []
    for k in range(len(p.grid)):
        value, viol = p.evaluate([k] * p.groups)
        if viol <= TOL:
            feasible.append((value, k))
    if not feasible:
        return Solution(None, None, "infeasible", {})
    _, k = min(feasible)
    return checked(p, [k] * p.groups)


def minimum_relaxation(p, tol=1e-6):
    """Bracket uniform additive relaxation of both floors and the disparity cap."""

    def ok(z):
        return build(replace(p, a=p.a - z, b=p.b - z, delta=p.delta + z), 1.0) is not None

    if ok(0):
        return 0.0, 0.0
    lo, hi = 0.0, 1.0
    if not ok(hi):
        raise ArithmeticError("No feasible policy after maximal probability relaxation")
    while hi - lo > tol:
        mid = (hi + lo) / 2
        if ok(mid):
            hi = mid
        else:
            lo = mid
    return lo, hi


def randomized(se, sp, n, opportunity=False):
    """Mixture of group thresholds with equality of pooled conditional rates."""
    G, K = se.shape
    if np.any(n <= 0):
        raise ValueError("Empty pooled class stratum")
    c = -((se * n[:, 1, None] + sp * n[:, 0, None]) / n.sum()).ravel()
    rows = G + (G - 1) * (1 if opportunity else 2)
    A = lil_matrix((rows, G * K))
    b = np.r_[np.ones(G), np.zeros(rows - G)]
    for g in range(G):
        A[g, g * K : (g + 1) * K] = 1
    row = G
    for rate in [se] if opportunity else [se, sp]:
        for g in range(1, G):
            A[row, :K] = -rate[0]
            A[row, g * K : (g + 1) * K] = rate[g]
            row += 1
    res = linprog(c, A_eq=A.tocsr(), b_eq=b, bounds=(0, 1), method="highs")
    if not res.success:
        raise ArithmeticError(res.message)
    return res.x.reshape(G, K)


def matched_sensitivity(se, sp, negative_weights, target, tolerance=1e-5):
    """Maximize minimum group sensitivity at an aggregate specificity band."""
    G, K = se.shape
    z = G * K
    A = lil_matrix((2 * G + 1, z + 1))
    for g in range(G):
        block = slice(g * K, (g + 1) * K)
        A[g, block] = 1
        A[G + g, block] = se[g]
        A[G + g, -1] = -1
        A[-1, block] = sp[g] * negative_weights[g]
    con = LinearConstraint(
        A.tocsr(),
        np.r_[np.ones(G), np.zeros(G), target - tolerance],
        np.r_[np.ones(G), np.full(G, np.inf), target + tolerance],
    )
    res = milp(
        np.r_[np.zeros(z), -1],
        integrality=np.r_[np.ones(z), 0],
        bounds=Bounds(0, 1),
        constraints=con,
        options={"time_limit": 30.0, "mip_rel_gap": 0.0},
    )
    return (np.argmax(res.x[:-1].reshape(G, K), axis=1) if res.success else None), res.message
