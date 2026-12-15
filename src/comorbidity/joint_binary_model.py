"""Four-outcome log-linear model with designs supplied separately for H, S and HS."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

CELLS = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 1]])


def logits(theta, designs):
    blocks = np.split(theta, np.cumsum([x.shape[1] for x in designs])[:-1])
    return np.column_stack([x @ coef for x, coef in zip(designs, blocks)]) @ CELLS.T


def probabilities(theta, designs):
    z = logits(theta, designs)
    return np.exp(z - logsumexp(z, axis=1, keepdims=True))


def likelihood(theta, designs, h, s, weight):
    idx = h + 2 * s
    z = logits(theta, designs)
    lp = z - logsumexp(z, axis=1, keepdims=True)
    residual = np.exp(lp) @ CELLS - CELLS[idx]
    grad = np.concatenate([x.T @ (weight * residual[:, j]) for j, x in enumerate(designs)])
    return -weight @ lp[np.arange(len(idx)), idx], grad


def information(theta, designs, weight):
    p = probabilities(theta, designs)
    mean = p @ CELLS
    blocks = []
    for j, x in enumerate(designs):
        row = []
        for k, y in enumerate(designs):
            cov = p @ (CELLS[:, j] * CELLS[:, k]) - mean[:, j] * mean[:, k]
            row.append(x.T @ ((weight * cov)[:, None] * y))
        blocks.append(row)
    return np.block(blocks)


def fit(designs, h, s, weight=None):
    h, s = np.asarray(h), np.asarray(s)
    if not np.isin(h, [0, 1]).all() or not np.isin(s, [0, 1]).all():
        raise ValueError("Both outcomes must be binary")
    h, s = h.astype(int), s.astype(int)
    counts = np.bincount(h + 2 * s, minlength=4)
    if counts.min() == 0 or any(np.linalg.matrix_rank(x) < x.shape[1] for x in designs):
        raise ValueError("Empty joint cell or rank-deficient predictor design")
    w = np.ones(len(h)) if weight is None else np.asarray(weight, float)
    if w.shape != h.shape or not np.isfinite(w).all() or np.any(w <= 0):
        raise ValueError("Invalid observation weights")
    start = np.zeros(sum(x.shape[1] for x in designs))
    res = minimize(
        likelihood,
        start,
        args=(designs, h, s, w / w.sum()),
        jac=True,
        method="L-BFGS-B",
        options={"ftol": 1e-14, "gtol": 1e-8, "maxiter": 500},
    )
    if not res.success or np.max(np.abs(res.jac)) > 1e-5:
        raise ArithmeticError(f"Joint model failed convergence: {res.message}")
    info = information(res.x, designs, w)
    condition = np.linalg.cond(info)
    if condition > 1e12:
        raise ArithmeticError("Ill-conditioned observed information; check separation")
    return (
        res.x,
        np.linalg.inv(info),
        {
            "condition_number": condition,
            "iterations": res.nit,
            "cell_counts": counts,
            "max_abs_gradient_per_unit_weight": np.max(np.abs(res.jac)),
        },
    )


def standardized(theta, designs, weights=None):
    p = np.average(probabilities(theta, designs), axis=0, weights=weights)
    return {"p00": p[0], "p10": p[1], "p01": p[2], "p11": p[3], "heart": p[1] + p[3], "stroke": p[2] + p[3]}
