import numpy as np
import pandas as pd

from certification.dkw_envelopes import Bands, envelopes, radius, sample_requirement
from decision_optimization import milp_solver, parametric_search
from decision_optimization.problem import enumeration, make_problem

from .io import table, write
from .simulation import oracle, population, values


def prevalence(pi, u, v):
    tp, fn, _tn, fp = pi * u, pi * (1 - u), (1 - pi) * v, (1 - pi) * (1 - v)
    return tp / (tp + fp), 2 * tp / (2 * tp + fn + fp)


def analytical(out, cfg):
    grid, se, sp, req = population(cfg)
    n, alpha = cfg["analytical_n"], cfg["analytical_alpha"]
    eps = radius(np.full((2, 2, 2), n), alpha)
    bands = envelopes(se, sp, eps)
    exact = Bands(se, se, sp, sp)
    answers = []
    for typ, env, outer in [("population", exact, False), ("inner", bands, False), ("outer", bands, True)]:
        p = make_problem(grid, env, outer=outer, **req)
        for label, solver in [
            ("enumeration", enumeration),
            ("MILP", milp_solver.solve),
            ("cumulative LP", lambda p: parametric_search.solve(p, "lp")),
            ("minimum cut", parametric_search.solve),
        ]:
            sol = solver(p)
            answers.append(
                {
                    "problem": typ,
                    "solver": label,
                    "objective": sol.objective,
                    "thresholds": str(grid[list(sol.indices)].tolist()) if sol.indices else None,
                    "feasible": sol.diagnostics.get("feasible"),
                    "status": sol.status,
                }
            )
    table(out, "solver_results", answers)
    t = np.linspace(0, 1, 201)
    u = 1 - t**2
    v = 1 - (1 - t) ** 3
    r = eps.max()
    pd.DataFrame(
        {
            "t": t,
            "se": u,
            "sp": v,
            "se_lower": np.maximum(0, u - r),
            "se_upper": np.minimum(1, u + r),
            "sp_lower": np.maximum(0, v - r),
            "sp_upper": np.minimum(1, v + r),
        }
    ).to_csv(out / "figure02.csv", index=False)
    ids = oracle(grid)
    ok, obj = values(exact, ids, req, grid)
    best = np.argmin(np.where(ok, obj, np.inf))
    pd.DataFrame(
        {
            "t0": grid[ids[:, 0]],
            "t1": grid[ids[:, 1]],
            "feasible": ok,
            "objective": obj,
            "optimum": np.arange(len(ids)) == best,
            "reference": np.all(grid[ids] == req["ref"], axis=1),
        }
    ).to_csv(out / "figure03.csv", index=False)
    rows = [
        {"gamma": g, "groups": G, "n": sample_requirement(2, G, alpha, g)}
        for G in (2, 3, 6, 10, 20)
        for g in np.geomspace(0.01, 0.5, 80)
    ]
    pd.DataFrame(rows).to_csv(out / "figure04.csv", index=False)
    rows = []
    for width in sorted({*np.linspace(0, 0.15, 61), float(r)}):
        b = envelopes(se, sp, np.full((2, 2, 2), width))
        inner, up = values(b, ids, req, grid)
        outer, low = values(b, ids, req, grid, True)
        U = up[inner].min() if inner.any() else np.nan
        L = low[outer].min() if outer.any() else np.nan
        rows.append({"radius": width, "lower": L, "upper": U, "population": obj[best], "gap": U - L})
    pd.DataFrame(rows).to_csv(out / "figure05.csv", index=False)
    pi = np.linspace(0.001, 0.999, 201)
    u, v = cfg["illustrative_prevalence_point"]
    ppv, f1 = prevalence(pi, u, v)
    pd.DataFrame(
        {
            "prevalence": pi,
            "precision": ppv,
            "f1": f1,
            "sensitivity": u,
            "specificity": v,
            "balanced_accuracy": (u + v) / 2,
        }
    ).to_csv(out / "figure06.csv", index=False)
    lower = next(x["objective"] for x in answers if x["problem"] == "outer")
    upper = next(x["objective"] for x in answers if x["problem"] == "inner")
    write(
        out / "certificate.json",
        {
            "radius": r,
            "beta_epsilon": 2 * r,
            "lower": lower,
            "upper": upper,
            "gap": upper - lower,
            "population": obj[best],
            "candidates": len(ids),
        },
    )
