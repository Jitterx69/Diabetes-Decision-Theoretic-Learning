from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Bands:
    se_lo: np.ndarray
    se_hi: np.ndarray
    sp_lo: np.ndarray
    sp_hi: np.ndarray


def radius(n, alpha=0.05, allocation=None, grid_size=1):
    """grid_size=1 is simultaneous DKW. K>1 is finite-grid Hoeffding."""
    n = np.asarray(n)
    if n.ndim != 3 or n.shape[-1] != 2 or (n < 0).any() or (n != np.floor(n)).any():
        raise ValueError("Expected nonnegative integer counts indexed by domain, group, class")
    if not 0 < alpha < 1 or grid_size < 1:
        raise ValueError("Invalid confidence level or grid size")
    a = np.full(n.shape, alpha / n.size) if allocation is None else np.asarray(allocation)
    if a.shape != n.shape or not np.isfinite(a).all() or (a <= 0).any() or a.sum() > alpha + 1e-14:
        raise ValueError("Invalid simultaneous failure budget")
    return np.sqrt(np.divide(np.log(2 * grid_size / a), 2 * n, out=np.full(n.shape, np.inf), where=n > 0))


def envelopes(se, sp, eps):
    def limits(rate, width):
        # Missing empirical class rates correspond to empty strata.
        vacuous = np.broadcast_to(np.isinf(width), rate.shape)
        if not np.all(np.isfinite(rate) | vacuous):
            raise ValueError("Nonfinite rate for a populated stratum")
        return (
            np.where(vacuous, 0.0, np.clip(rate - width, 0, 1)),
            np.where(vacuous, 1.0, np.clip(rate + width, 0, 1)),
        )

    return Bands(*limits(se, eps[..., 1, None]), *limits(sp, eps[..., 0, None]))


def sample_requirement(E, G, alpha, gamma):
    if min(E, G, gamma) <= 0 or not 0 < alpha < 1:
        raise ValueError("Invalid margin or confidence parameters")
    return int(np.ceil(8 * np.log(4 * E * G / alpha) / gamma**2))
