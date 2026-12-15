import math
from dataclasses import dataclass
from itertools import product

import numpy as np

TOL = 1e-10


@dataclass(frozen=True)
class Problem:
    grid: np.ndarray
    se: np.ndarray
    sp: np.ndarray
    upper_pair: np.ndarray
    lower_pair: np.ndarray
    error: np.ndarray
    a: np.ndarray
    b: np.ndarray
    delta: float
    penalty: float
    ref: float

    def __post_init__(self):
        E, G, K = self.error.shape
        if min(E, G, K) < 1 or self.grid.shape != (K,) or np.any(np.diff(self.grid) <= 0):
            raise ValueError("Invalid ordered threshold family")
        for v in (self.se, self.sp, self.upper_pair, self.lower_pair, self.error):
            if v.shape != (E, G, K) or not np.isfinite(v).all() or v.min() < -TOL or v.max() > 1 + TOL:
                raise ValueError("Invalid coefficient table")
        if (
            any((np.diff(v, axis=-1) > TOL).any() for v in (self.se, self.upper_pair, self.lower_pair))
            or (np.diff(self.sp, axis=-1) < -TOL).any()
        ):
            raise ValueError("Operating coefficients violate monotonicity")
        if (
            self.penalty < 0
            or not np.isfinite([*self.grid, *self.a, *self.b, self.delta, self.penalty, self.ref]).all()
        ):
            raise ValueError("Invalid policy parameters")

    @property
    def groups(self):
        return self.error.shape[1]

    def evaluate(self, indices):
        g = np.arange(self.groups)
        k = np.asarray(indices, int)
        se, sp = self.se[:, g, k], self.sp[:, g, k]
        pairs = self.upper_pair[:, g, k][:, :, None] - self.lower_pair[:, g, k][:, None, :]
        pairs[:, g, g] = -np.inf
        violation = max(0.0, (self.a - se).max(), (self.b - sp).max(), pairs.max() - self.delta)
        risk = self.error[:, g, k].max()
        return float(risk + self.penalty * np.abs(self.grid[k] - self.ref).mean()), float(violation)


def make_problem(grid, bands, a, b, delta, penalty, ref, outer=False):
    s, t = (bands.se_hi, bands.sp_hi) if outer else (bands.se_lo, bands.sp_lo)
    u, l = (bands.se_lo, bands.se_hi) if outer else (bands.se_hi, bands.se_lo)
    G = s.shape[1]
    return Problem(
        np.asarray(grid),
        s,
        t,
        u,
        l,
        1 - (s + t) / 2,
        np.broadcast_to(a, (G,)),
        np.broadcast_to(b, (G,)),
        delta,
        penalty,
        ref,
    )


@dataclass
class Solution:
    indices: tuple | None
    objective: float | None
    status: str
    diagnostics: dict


def enumerate_policies(p, limit=100000):
    count = len(p.grid) ** p.groups
    if count > limit:
        raise ValueError(f"Enumeration requires {count} policies, limit is {limit}")
    return [(k, *p.evaluate(k)) for k in product(range(len(p.grid)), repeat=p.groups)]


def enumeration(p, limit=100000):
    rows = enumerate_policies(p, limit)
    feasible = [(v, k) for k, v, viol in rows if viol <= TOL]
    if not feasible:
        return Solution(None, None, "infeasible", {"candidates": len(rows), "feasible": 0})
    v, k = min(feasible)
    return Solution(k, v, "optimal", {"candidates": len(rows), "feasible": len(feasible)})


def checked(p, k, **diagnostics):
    value, violation = p.evaluate(k)
    if not math.isfinite(value) or violation > 1e-7:
        raise ArithmeticError(f"Infeasible solver policy, violation {violation}")
    return Solution(tuple(map(int, k)), value, "optimal", {**diagnostics, "violation": violation})
