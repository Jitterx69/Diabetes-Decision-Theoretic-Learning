import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from .problem import Solution, checked


def solve(p, time_limit=60.0):
    E, G, K = p.error.shape
    u = G * K
    rows, cols, data, lb, ub = [], [], [], [], []

    def add(parts, low=-np.inf, high=np.inf):
        row = len(lb)
        for ids, values in parts:
            rows.extend([row] * len(ids))
            cols.extend(ids)
            data.extend(values)
        lb.append(low)
        ub.append(high)

    idx = np.arange(u).reshape(G, K)
    for g in range(G):
        add([(idx[g], np.ones(K))], 1, 1)
        for e in range(E):
            add([(idx[g], p.se[e, g])], low=p.a[g])
            add([(idx[g], p.sp[e, g])], low=p.b[g])
            add([(idx[g], p.error[e, g]), ([u], [-1])], high=0)
            for h in range(G):
                if h != g:
                    add([(idx[g], p.upper_pair[e, g]), (idx[h], -p.lower_pair[e, h])], high=p.delta)
    matrix = coo_matrix((data, (rows, cols)), shape=(len(lb), u + 1)).tocsr()
    c = np.r_[np.tile(p.penalty / G * np.abs(p.grid - p.ref), G), 1.0]
    res = milp(
        c,
        integrality=np.r_[np.ones(u), 0],
        bounds=Bounds(np.zeros(u + 1), np.ones(u + 1)),
        constraints=LinearConstraint(matrix, lb, ub),
        options={"mip_rel_gap": 0.0, "time_limit": time_limit},
    )
    info = {key: getattr(res, key, None) for key in ("message", "mip_gap", "mip_dual_bound", "fun")}
    if res.status == 2:
        return Solution(None, None, "infeasible", info)
    if res.status != 0 or res.mip_gap > 1e-8:
        return Solution(None, None, "unresolved", info)
    return checked(p, res.x[:u].reshape(G, K).argmax(axis=1), **info)
