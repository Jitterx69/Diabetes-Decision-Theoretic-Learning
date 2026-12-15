import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from .graph_closure import SINK, SOURCE


def recover(c, x, target, tol=1e-7):
    # A common level cut decomposes an order-polytope point into integral vertices.
    for level in sorted({float(v) for v in x.values() if v > 0} | {1.0}):
        active = {node for node, value in x.items() if value >= level} | {SOURCE}
        if any(a in active and b not in active for a, b in c.arcs):
            continue
        cost = sum(w for node, w in c.weights.items() if node in active)
        if abs(cost - target) <= tol:
            return c.recover(active)
    raise ArithmeticError("Integral level cut failed feasibility or cost check")


def fixed(c):
    nodes = [SOURCE, SINK, *c.weights]
    idx = {v: i for i, v in enumerate(nodes)}
    arcs = sorted(c.arcs, key=str)
    row = np.repeat(np.arange(len(arcs)), 2)
    col = [idx[x] for edge in arcs for x in edge]
    A = coo_matrix((np.tile([1.0, -1.0], len(arcs)), (row, col)), shape=(len(arcs), len(nodes))).tocsr()
    res = linprog(
        [0.0, 0.0, *c.weights.values()],
        A_ub=A,
        b_ub=np.zeros(len(arcs)),
        bounds=[(1, 1), (0, 0)] + [(0, 1)] * len(c.weights),
        method="highs",
    )
    if not res.success:
        raise ArithmeticError(res.message)
    return recover(c, dict(zip(nodes, res.x)), res.fun)
