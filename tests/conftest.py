import numpy as np
import pytest

from certification.dkw_envelopes import Bands, envelopes, radius
from ddtl.io import config
from ddtl.simulation import population
from decision_optimization.problem import make_problem


@pytest.fixture
def fixture():
    grid, se, sp, req = population(config("monte_carlo"))
    eps = radius(np.full((2, 2, 2), 2000))
    exact = Bands(se, se, sp, sp)
    b = envelopes(se, sp, eps)
    return tuple(
        make_problem(grid, band, outer=outer, **req)
        for band, outer in [(exact, False), (b, False), (b, True)]
    )
