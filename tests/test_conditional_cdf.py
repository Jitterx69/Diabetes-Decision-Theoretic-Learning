import numpy as np

from empirical_process.conditional import cdf, operating


def test_ecdf_and_left_limits():
    s = [0, 0.2, 0.2, 1]
    np.testing.assert_equal(cdf(s, [0, 0.2, 1]), [0.25, 0.75, 1])
    np.testing.assert_equal(cdf(s, [0, 0.2, 1], left_limit=True), [0, 0.25, 0.75])


def test_empty_domain_class():
    se, sp, n = operating([0.5], [1], [0], [1], [1, 2], [0], [0, 0.5, 1])
    assert n[1].sum() == 0 and np.isnan(sp).all()
    np.testing.assert_equal(se[0, 0], [1, 1, 0])
