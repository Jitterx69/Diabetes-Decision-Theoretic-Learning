import numpy as np
from scipy.optimize._numdiff import approx_derivative

from comorbidity.joint_binary_model import fit, information, likelihood, probabilities


def test_joint_identities_and_derivatives():
    rng = np.random.default_rng(49)
    x = np.column_stack([np.ones(40), rng.normal(size=40)])
    designs = [x, x, x]
    theta = rng.normal(size=6)
    w = np.ones(40)
    h, s = rng.integers(0, 2, (2, 40))
    p = probabilities(theta, designs)
    np.testing.assert_allclose(p.sum(axis=1), 1)
    np.testing.assert_allclose(p[:, 0] * p[:, 3] / (p[:, 1] * p[:, 2]), np.exp(x @ theta[4:]))
    loss = lambda t: likelihood(t, designs, h, s, w)
    np.testing.assert_allclose(
        approx_derivative(lambda t: loss(t)[0], theta).ravel(), loss(theta)[1], atol=1e-6
    )
    np.testing.assert_allclose(
        approx_derivative(lambda t: loss(t)[1], theta), information(theta, designs, w), atol=1e-6
    )
    assert fit(designs, h, s)[2]["iterations"] > 0
