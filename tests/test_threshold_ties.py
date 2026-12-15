import numpy as np

from empirical_process.conditional import operating


def test_endpoints():
    se, sp, _ = operating(
        [0, 0, 1, 1], [0] * 4, [0] * 4, [0, 1, 0, 1], [0], [0], [0, 1, np.nextafter(1.0, 2.0)]
    )
    np.testing.assert_equal(se[0, 0], [1, 0.5, 0])
    np.testing.assert_equal(sp[0, 0], [0, 0.5, 1])
