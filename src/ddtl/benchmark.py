import resource
import signal
import time
from itertools import product

import numpy as np

from certification.dkw_envelopes import Bands
from decision_optimization.milp_solver import solve as milp
from decision_optimization.parametric_search import solve
from decision_optimization.problem import enumeration, make_problem

from .io import table


def _timeout(sig, frame):
    raise TimeoutError("Per-solver wall-clock budget reached")


def benchmark(out, cfg, profile, total_seconds=240):
    settings = cfg["benchmark"][profile]
    rows = []
    start = time.monotonic()
    for E, G, K in product(settings["E"], settings["G"], settings["K"]):
        rng = np.random.default_rng(np.random.SeedSequence([cfg["seed"], E, G, K]))
        grid = np.linspace(0, 1, K)
        se = 1 - grid ** rng.uniform(1.8, 2.8, (E, G, 1))
        sp = 1 - (1 - grid) ** rng.uniform(2.2, 3.2, (E, G, 1))
        p = make_problem(grid, Bands(se, se, sp, sp), 0.45, 0.5, 0.2, 0.1, 0.5)
        optimum = None
        for rep in range(settings["repeats"]):
            for name, solver in [
                ("enumeration", enumeration),
                ("MILP", milp),
                ("LP", lambda p: solve(p, "lp")),
                ("cut", solve),
            ]:
                info = {
                    "E": E,
                    "G": G,
                    "K": K,
                    "repeat": rep,
                    "solver": name,
                    "levels": len(np.unique(p.error.max(axis=0))),
                }
                if (name == "enumeration" and K**G > 100000) or time.monotonic() - start >= total_seconds:
                    rows.append(dict(**info, status="budget exclusion"))
                    continue
                then = time.perf_counter()
                previous = signal.signal(signal.SIGALRM, _timeout)
                signal.setitimer(
                    signal.ITIMER_REAL,
                    min(settings["seconds"], max(0.01, total_seconds - (time.monotonic() - start))),
                )
                try:
                    sol = solver(p)
                    if sol.objective is not None and optimum is None:
                        optimum = sol.objective
                    row = dict(
                        status=sol.status,
                        objective=sol.objective,
                        discrepancy=abs(sol.objective - optimum) if sol.objective is not None else None,
                        **{k: v for k, v in sol.diagnostics.items() if k not in ("levels", "message")},
                    )
                except TimeoutError:
                    row = {"status": "timeout"}
                finally:
                    signal.setitimer(signal.ITIMER_REAL, 0)
                    signal.signal(signal.SIGALRM, previous)
                rows.append(
                    dict(
                        **info,
                        **row,
                        seconds=time.perf_counter() - then,
                        process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    )
                )
    d = table(out, "benchmark_trials", rows)
    agg = (
        d[d.status == "optimal"]
        .groupby(["E", "G", "K", "solver"])
        .seconds.agg(["median", "min", "max", "count"])
        .reset_index()
    )
    table(out, "benchmark_summary", agg)
