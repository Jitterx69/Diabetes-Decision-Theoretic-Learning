import json
from dataclasses import replace

import numpy as np
import pandas as pd

from certification.dkw_envelopes import Bands, envelopes
from decision_optimization.comparators import matched_sensitivity, minimum_relaxation, randomized, shared
from decision_optimization.parametric_search import solve
from decision_optimization.problem import make_problem
from empirical_process.conditional import operating

from .development import GROUPS
from .io import table


def execute(out, cfg, policy_dir):
    z = np.load(policy_dir / "conditional.npz")
    grid, se, sp, n, eps = [z[k] for k in ("grid", "se", "sp", "n", "epsilon")]
    spec = json.loads((policy_dir / "policy.json").read_text())
    req = spec["requirements"]
    bands = envelopes(se, sp, eps)
    p = make_problem(grid, bands, **req)
    exact = make_problem(grid, Bands(se, se, sp, sp), **req)
    rows = []
    for label, instance, solver in [
        ("B5 empirical constrained", exact, solve),
        ("B6 conservative shared", p, shared),
        ("B7 conservative grouped", p, solve),
        ("No sensitivity floor", replace(p, a=np.zeros_like(p.a)), solve),
        ("No specificity floor", replace(p, b=np.zeros_like(p.b)), solve),
        ("No disparity cap", replace(p, delta=1.0), solve),
        ("No regularization", replace(p, penalty=0.0), solve),
    ]:
        sol = solver(instance)
        rows.append(
            {"policy": label, "status": sol.status, "objective": sol.objective, "indices": str(sol.indices)}
        )
    for e in range(len(n)):
        env = Bands(*[v[e : e + 1] for v in (bands.se_lo, bands.se_hi, bands.sp_lo, bands.sp_hi)])
        sol = solve(make_problem(grid, env, **req))
        rows.append(
            {
                "policy": f"Single development domain {e}",
                "status": sol.status,
                "objective": sol.objective,
                "indices": str(sol.indices),
            }
        )
    from pathlib import Path

    df = pd.read_parquet(Path(spec["training_path"]) / (cfg["model_search"]["primary"] + "_policy.parquet"))
    cohort = cfg["cohort_harmonization"]
    rs, rp, _rn = operating(
        df.raw, df.year, df.group, df[cohort["response"]], cohort["development"], GROUPS, grid
    )
    raw = solve(make_problem(grid, envelopes(rs, rp, eps), **req))
    rows.append(
        {
            "policy": "Raw score same numerical grid",
            "status": raw.status,
            "objective": raw.objective,
            "indices": str(raw.indices),
        }
    )
    table(out, "ablations", rows)
    lo, hi = minimum_relaxation(p)
    table(out, "uniform_relaxation", [{"lower": lo, "upper": hi}])
    # Equal-weight domains; within-domain conditional group mass follows the observed sample.
    mix = n / n.sum(axis=1, keepdims=True)
    mass = mix.mean(axis=0)
    s = (se * mix[:, :, 1, None]).mean(axis=0) / mass[:, 1, None]
    t = (sp * mix[:, :, 0, None]).mean(axis=0) / mass[:, 0, None]
    sa = (s * mass[:, 1, None]).sum(axis=0)
    ta = (t * mass[:, 0, None]).sum(axis=0)
    prevalence = (n[:, :, 1].sum(axis=1) / n.sum(axis=(1, 2))).mean()
    f1 = 2 * prevalence * sa / (prevalence * (1 + sa) + (1 - prevalence) * (1 - ta))
    baselines = []
    for label, k in [
        ("B0 default", np.full(len(s), np.argmin(abs(grid - 0.5)))),
        ("B1 global F1", np.full(len(s), np.argmax(f1))),
        ("B2 global BA", np.full(len(s), np.argmax(sa + ta))),
        ("B3 group BA", np.argmax(s + t, axis=1)),
    ]:
        for g, i in enumerate(k):
            baselines.append(
                {
                    "policy": label,
                    "group": g,
                    "threshold": grid[i],
                    "mixture_weight": 1.0,
                    "se": s[g, i],
                    "sp": t[g, i],
                }
            )
    for opportunity in (True, False):
        weights = randomized(s, t, mass, opportunity)
        for g, k in zip(*np.where(weights > 1e-9)):
            baselines.append(
                {
                    "policy": "B4 equal opportunity" if opportunity else "B4 equalized odds",
                    "group": g,
                    "threshold": grid[k],
                    "mixture_weight": weights[g, k],
                    "se": s[g, k],
                    "sp": t[g, k],
                }
            )
    if spec["thresholds"] is not None:
        k = np.searchsorted(grid, spec["thresholds"])
        target = (t[np.arange(len(s)), k] * mass[:, 0]).sum()
        chosen, msg = matched_sensitivity(s, t, mass[:, 0], target)
        if chosen is not None:
            for g, i in enumerate(chosen):
                baselines.append(
                    {
                        "policy": "Matched-specificity maximin sensitivity",
                        "group": g,
                        "threshold": grid[i],
                        "mixture_weight": 1.0,
                        "se": s[g, i],
                        "sp": t[g, i],
                    }
                )
        table(out, "matched_milp_status", [{"message": msg}])
    d = table(out, "baseline_components", baselines)
    d["expected_se"] = d.se * d.mixture_weight
    d["expected_sp"] = d.sp * d.mixture_weight
    table(
        out,
        "baseline_expected",
        d.groupby(["policy", "group"])[["expected_se", "expected_sp"]].sum().reset_index(),
    )
