"""Independent check of the full continuous CDF coverage, using explicit score draws."""

import numpy as np

from certification.dkw_envelopes import radius
from statistical_inference.metrics import cp

from .io import table


def execute(out, cfg, profile):
    opts = cfg["profiles"][profile]
    P, Q = np.array(cfg["P"]), np.array(cfg["Q"])
    seed = np.random.SeedSequence([cfg["seed"], 103])
    summary = []
    for n in opts["samples"]:
        counts = np.full((*P.shape, 2), n)
        rng = np.random.default_rng(seed.spawn(1)[0])
        radii = [radius(counts, a).max() for a in opts["alphas"]]
        hits = np.zeros(len(radii), int)
        for _ in range(opts["replications"]):
            maximum = 0.0
            for e, g in np.ndindex(P.shape):
                for pos in (False, True):
                    s = np.sort(rng.beta(P[e, g], 1, n) if pos else rng.beta(1, Q[e, g], n))
                    F = s ** P[e, g] if pos else 1 - (1 - s) ** Q[e, g]
                    D = max(np.max(np.arange(1, n + 1) / n - F), np.max(F - np.arange(n) / n))
                    maximum = max(maximum, D)
            hits += maximum <= np.asarray(radii)
        for a, k in zip(opts["alphas"], hits):
            N = opts["replications"]
            lo, hi = cp(k, N, 0.05)
            summary.append(
                {
                    "n": n,
                    "alpha": a,
                    "replications": N,
                    "full_CDF_coverage": k / N,
                    "mcse": np.sqrt(k / N * (1 - k / N) / N),
                    "lower": lo,
                    "upper": hi,
                }
            )
    table(out, "full_cdf_coverage", summary)
