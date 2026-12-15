"""Finite-grid certification under known beta score laws."""

from itertools import product

import numpy as np
import pandas as pd

from certification.dkw_envelopes import Bands, envelopes, radius
from decision_optimization.problem import TOL
from statistical_inference.metrics import cp

from .io import table


def population(cfg, scenario="principal"):
    P, Q = np.array(cfg["P"], float), np.array(cfg["Q"], float)
    req = cfg["requirements"].copy()
    grid = np.linspace(0, 1, cfg["grid_intervals"] + 1)
    t = grid
    if scenario == "no_interior":
        P[:] = 2
        Q[:] = 3
        req["delta"] = 0.0
    elif scenario == "incompatible":
        req.update(a=0.99, b=0.99)
    elif scenario == "shape":
        P *= 1.3
        Q *= 0.9
    elif scenario == "heterogeneous":
        P[1] *= 0.65
        Q[0] *= 0.75
    elif scenario == "quantized":
        t = np.ceil(np.round(grid * 10, 10)) / 10
    elif scenario not in ("principal", "boundary", "imbalanced"):
        raise ValueError(scenario)
    se = 1 - t ** P[:, :, None]
    sp = 1 - (1 - t) ** Q[:, :, None]
    if scenario == "boundary":
        req["a"] = float(se[:, :, len(t) // 2].min())
    return grid, se, sp, req


def oracle(grid):
    i, j = np.meshgrid(np.arange(len(grid)), np.arange(len(grid)), indexing="ij")
    return np.column_stack([i.ravel(), j.ravel()])


def values(bands, ids, req, grid, outer=False):
    """Vectorized two-group exhaustive oracle with arbitrary leading replicate dimensions."""
    s, t = (bands.se_hi, bands.sp_hi) if outer else (bands.se_lo, bands.sp_lo)
    u, l = (bands.se_lo, bands.se_hi) if outer else (bands.se_hi, bands.se_lo)
    k, j = ids.T

    def take(v, h, indices):
        return v[..., h, :][..., indices]

    # Reduce over domains before indexing whenever the constraints permit it.
    floor = ((s >= req["a"] - TOL) & (t >= req["b"] - TOL)).all(axis=-3)
    allowed = take(floor, 0, k) & take(floor, 1, j)
    for h, g, hi, lo in [(0, 1, k, j), (1, 0, j, k)]:
        allowed &= (take(u, h, hi) - take(l, g, lo) <= req["delta"] + TOL).all(axis=-2)
    risk = (1 - (s + t) / 2).max(axis=-3)
    value = np.maximum(take(risk, 0, k), take(risk, 1, j)) + req["penalty"] * np.abs(
        grid[ids] - req["ref"]
    ).mean(axis=1)
    return allowed, value


def trials(cfg, profile):
    settings = cfg["profiles"][profile]
    master = np.random.SeedSequence(cfg["seed"])
    for scenario, n, alpha in product(cfg["scenarios"], settings["samples"], settings["alphas"]):
        stream = master.spawn(1)[0]
        rng = np.random.default_rng(stream)
        t, se, sp, req = population(cfg, scenario)
        ids = oracle(t)
        truth, true_value = values(Bands(se, se, sp, sp), ids, req, t)
        opt = true_value[truth].min() if truth.any() else np.nan
        counts = np.full((*se.shape[:2], 2), n)
        if scenario == "imbalanced":
            counts[1, 1, 1] = max(1, n // 20)
        eps = radius(counts, alpha)
        for start in range(0, settings["replications"], 32):
            R = min(32, settings["replications"] - start)
            draws = []
            for rates, cls in ((1 - se, 1), (sp, 0)):
                emp = np.empty((R, *se.shape))
                for e, g in np.ndindex(se.shape[:2]):
                    probs = np.diff(np.r_[0, rates[e, g], 1]).clip(0, 1)
                    hist = rng.multinomial(counts[e, g, cls], probs / probs.sum(), R)
                    emp[:, e, g, :] = hist.cumsum(axis=-1)[:, :-1] / counts[e, g, cls]
                draws.append(emp)
            bands = envelopes(1 - draws[0], draws[1], eps)
            inner, upper = values(bands, ids, req, t)
            outer, lower = values(bands, ids, req, t, True)
            chosen = np.where(inner, upper, np.inf).argmin(axis=1)
            up = np.where(inner, upper, np.inf).min(axis=1)
            low = np.where(outer, lower, np.inf).min(axis=1)
            coverage = (
                (bands.se_lo <= se + TOL)
                & (bands.se_hi >= se - TOL)
                & (bands.sp_lo <= sp + TOL)
                & (bands.sp_hi >= sp - TOL)
            ).all(axis=(1, 2, 3))
            for i in range(R):
                pos = inner[i].any()
                neg = not outer[i].any()
                valid = bool(truth[chosen[i]]) if pos else None
                yield {
                    "scenario": scenario,
                    "n": n,
                    "alpha": alpha,
                    "replication": start + i,
                    "spawn_key": str(stream.spawn_key),
                    "truth_count": truth.sum(),
                    "true_optimum": opt,
                    "grid_coverage": coverage[i],
                    "enclosure": (~inner[i] | truth).all() and (~truth | outer[i]).all(),
                    "false_positive": bool(pos and not valid),
                    "false_incompatibility": bool(neg and truth.any()),
                    "indeterminate": not pos and not neg,
                    "returned": pos,
                    "successful_certification": bool(pos and valid),
                    "conditional_invalid": (not valid) if pos else None,
                    "selected_i": int(ids[chosen[i], 0]) if pos else None,
                    "selected_j": int(ids[chosen[i], 1]) if pos else None,
                    "selected_population_value": true_value[chosen[i]] if pos else np.nan,
                    "regret": true_value[chosen[i]] - opt if valid else np.nan,
                    "lower": low[i] if not neg else np.nan,
                    "upper": up[i] if pos else np.nan,
                    "gap": up[i] - low[i] if pos and not neg else np.nan,
                }


def monte_carlo(out, cfg, profile):
    df = pd.DataFrame(trials(cfg, profile))
    df.to_parquet(out / "replications.parquet", index=False)
    summary = []
    for (scenario, n, alpha), group in df.groupby(["scenario", "n", "alpha"]):
        for event in (
            "grid_coverage",
            "enclosure",
            "returned",
            "successful_certification",
            "indeterminate",
            "false_positive",
            "false_incompatibility",
            "conditional_invalid",
        ):
            values = group[event].dropna()
            total, k = len(values), int(values.sum())
            lo, hi = cp(k, total, 0.05)
            freq = k / total if total else np.nan
            summary.append(
                {
                    "scenario": scenario,
                    "n": n,
                    "alpha": alpha,
                    "event": event,
                    "trials": total,
                    "events": k,
                    "frequency": freq,
                    "mcse": np.sqrt(freq * (1 - freq) / total) if total else np.nan,
                    "ci_lower": lo if total else np.nan,
                    "ci_upper": hi if total else np.nan,
                }
            )
    return table(out, "simulation_summary", summary)
