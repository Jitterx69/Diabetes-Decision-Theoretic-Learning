from time import perf_counter

import numpy as np

from . import cumulative_lp, minimum_cut
from .graph_closure import build
from .problem import TOL, Solution, checked


def solve(p, method="cut", rational=False):
    if method not in ("cut", "lp"):
        raise ValueError("Unknown closure optimizer")
    levels = np.unique(p.error.max(axis=0))
    stats = {
        "levels": len(levels),
        "subproblems": 0,
        "rejected": 0,
        "build_seconds": 0.0,
        "solve_seconds": 0.0,
        "max_nodes": 0,
        "max_hard_arcs": 0,
    }

    def at(r):
        start = perf_counter()
        c = build(p, r)
        stats["build_seconds"] += perf_counter() - start
        stats["subproblems"] += 1
        if c is None:
            stats["rejected"] += 1
            return None
        stats["max_nodes"] = max(stats["max_nodes"], len(c.weights) + 2)
        stats["max_hard_arcs"] = max(stats["max_hard_arcs"], len(c.arcs))
        start = perf_counter()
        k = minimum_cut.fixed(c, rational) if method == "cut" else cumulative_lp.fixed(c)
        stats["solve_seconds"] += perf_counter() - start
        result = checked(p, k)
        if p.error[:, np.arange(p.groups), k].max() > r + TOL:
            raise ArithmeticError("Recovered policy exceeds epigraph bound")
        return result

    best = None
    if p.penalty == 0:
        lo, hi = 0, len(levels) - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            answer = at(levels[mid])
            if answer is None:
                lo = mid + 1
            else:
                best, hi = answer, mid - 1
    else:
        for r in levels:
            if best and r > best.objective + TOL:
                break
            answer = at(r)
            if answer and (best is None or answer.objective < best.objective):
                best = answer
    if best is None:
        return Solution(None, None, "infeasible", stats)
    best.diagnostics.update(stats)
    return best
