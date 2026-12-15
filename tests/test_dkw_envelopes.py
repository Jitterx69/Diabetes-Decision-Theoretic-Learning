import numpy as np
import pytest

from certification.dkw_envelopes import envelopes, radius, sample_requirement


def test_allocation_and_empty_strata():
    n = np.full((2, 2, 2), 2000)
    n[0, 0, 0] = 0
    e = radius(n)
    assert np.isinf(e[0, 0, 0]) and e.max() == np.inf
    assert e[1, 0, 1] == pytest.approx(0.037974731717)
    se = np.array([[[1, 0.2]] * 2] * 2)
    sp = 1 - se
    b = envelopes(se, sp, e)
    np.testing.assert_equal(b.sp_lo[0, 0], [0, 0])
    np.testing.assert_equal(b.sp_hi[0, 0], [1, 1])
    assert (np.diff(b.se_lo) <= 0).all() and (np.diff(b.sp_hi) >= 0).all()
    with pytest.raises(ValueError):
        radius(n, 0.05, np.full(n.shape, 0.01))
    assert (radius(n, grid_size=21) >= e).all()
    assert sample_requirement(2, 2, 0.05, 0.15) == int(np.ceil(8 * np.log(320) / 0.15**2))
