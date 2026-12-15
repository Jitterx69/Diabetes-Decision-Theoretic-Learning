import numpy as np

from decision_optimization.problem import enumeration


def test_population_and_bounds(fixture):
    pop, inner, outer = map(enumeration, fixture)
    np.testing.assert_allclose(
        [pop.objective, inner.objective, outer.objective, inner.objective - outer.objective],
        [0.220533820209, 0.261286164339, 0.182559088492, 0.078727075847],
        atol=1e-11,
        rtol=0,
    )
    assert pop.indices == (10, 10) and inner.indices == (9, 11)
