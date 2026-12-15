import numpy as np
import pytest

from certification.dkw_envelopes import Bands
from decision_optimization.milp_solver import solve as milp
from decision_optimization.parametric_search import solve
from decision_optimization.problem import enumeration, make_problem


@pytest.mark.parametrize("seed", range(12))
def test_random_tables(seed):
    rng = np.random.default_rng(seed)
    E, G, K = 1 + seed % 2, 1 + seed % 3, 1 + seed % 5
    grid = np.linspace(0, 1, K)
    se = np.sort(rng.uniform(size=(E, G, K)), axis=-1)[..., ::-1]
    sp = np.sort(rng.uniform(size=(E, G, K)), axis=-1)
    p = make_problem(grid, Bands(se, se, sp, sp), 0.25, 0.2, 0.4, seed % 2 * 0.3, 0.5)
    sols = [enumeration(p), milp(p), solve(p, "lp"), solve(p, "cut", True)]
    for sol in sols:
        assert sol.status == sols[0].status
        if sol.indices is not None:
            assert p.evaluate(sol.indices)[1] < 1e-8
            assert sol.objective == pytest.approx(sols[0].objective, abs=1e-8)


def test_fixture_solvers(fixture):
    for p in fixture:
        value = enumeration(p).objective
        for sol in [solve(p), solve(p, "lp"), milp(p)]:
            assert sol.objective == pytest.approx(value, abs=2e-9)
