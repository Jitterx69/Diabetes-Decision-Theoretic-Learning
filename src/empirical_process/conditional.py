"""Conditional score distributions for decisions S >= t."""

import numpy as np


def cdf(scores, thresholds, *, left_limit=False):
    s = np.asarray(scores, float)
    t = np.asarray(thresholds, float)
    if s.ndim != 1 or not np.isfinite(s).all() or not np.isfinite(t).all():
        raise ValueError("Expected finite scalar scores and thresholds")
    if not s.size:
        return np.full(t.shape, np.nan)
    return np.searchsorted(np.sort(s), t, side="left" if left_limit else "right") / s.size


def operating(scores, domain, group, response, domains, groups, grid):
    arrays = [np.asarray(x) for x in (scores, domain, group, response)]
    s, e, g, y = arrays
    if any(x.shape != s.shape for x in arrays) or not np.isin(y, [0, 1]).all():
        raise ValueError("Misaligned observations or nonbinary response")
    if not np.isin(e, domains).all() or not np.isin(g, groups).all():
        raise ValueError("An observed domain or subgroup is missing from the protocol")
    n = np.zeros((len(domains), len(groups), 2), int)
    rates = np.empty(n.shape + (len(grid),))
    for i, d in enumerate(domains):
        for j, h in enumerate(groups):
            for k in (0, 1):
                v = s[(e == d) & (g == h) & (y == k)]
                n[i, j, k] = len(v)
                rates[i, j, k] = cdf(v, grid, left_limit=True)
    return 1 - rates[:, :, 1], rates[:, :, 0], n
