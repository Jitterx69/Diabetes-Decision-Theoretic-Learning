from dataclasses import dataclass

import networkx as nx
import numpy as np

from .problem import TOL

SOURCE, SINK = "source", "sink"


@dataclass
class Closure:
    candidates: list
    arcs: set
    weights: dict

    def recover(self, active):
        return tuple(
            int(v[sum((g, j) in active for j in range(1, len(v)))]) for g, v in enumerate(self.candidates)
        )


def build(p, r):
    valid = (
        (p.se >= p.a[None, :, None] - TOL) & (p.sp >= p.b[None, :, None] - TOL) & (p.error <= r + TOL)
    ).all(axis=0)
    v = [np.flatnonzero(mask) for mask in valid]
    if any(len(t) == 0 for t in v):
        return None
    arcs, weights = set(), {}

    def vertex(g, j):
        if j == 0:
            return SOURCE
        if j == len(v[g]):
            return SINK
        return (g, int(j))

    for h, candidates in enumerate(v):
        costs = p.penalty / p.groups * np.abs(p.grid[candidates] - p.ref)
        for j, w in enumerate(np.diff(costs), 1):
            weights[h, j] = float(w)
            arcs.add((vertex(h, j), vertex(h, j - 1)))
        for g in range(p.groups):
            if g == h:
                continue
            # Increasing the threshold in h decreases the allowed upper Se in g.
            required = np.zeros(len(candidates), int)
            for e in range(p.error.shape[0]):
                upper = p.upper_pair[e, g, v[g]]
                allowed = p.lower_pair[e, h, candidates] + p.delta + TOL
                required = np.maximum(required, np.searchsorted(-upper, -allowed))
            for j, k in enumerate(required):
                if k and (j == 0 or k != required[j - 1]):
                    arcs.add((vertex(h, j), vertex(g, k)))
    hard = nx.DiGraph()
    hard.add_nodes_from([SOURCE, SINK, *weights])
    hard.add_edges_from(arcs)
    if nx.has_path(hard, SOURCE, SINK):
        return None
    return Closure(v, arcs, weights)
