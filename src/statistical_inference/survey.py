"""Taylor linearization of ratios on the full survey design with domain indicators."""

import numpy as np
import pandas as pd


def kish(weights):
    w = np.asarray(weights, float)
    if not np.isfinite(w).all() or np.any(w <= 0):
        raise ValueError("Invalid sampling weights")
    return w.sum() ** 2 / (w @ w)


def ratios(design, numerator, denominator):
    """Return joint estimates and covariance. Lonely PSUs require a survey-specific rule."""
    w = design.weight.to_numpy()
    kish(w)
    x, y = np.asarray(numerator, float), np.asarray(denominator, float)
    if x.ndim != 2 or x.shape != y.shape or x.shape[0] != len(w):
        raise ValueError("Misaligned survey variables")
    mass = w @ y
    if (mass <= 0).any():
        raise ValueError("Empty survey analysis domain")
    estimate = (w @ x) / mass
    influence = w[:, None] * (x - y * estimate) / mass
    return estimate, psu_covariance(design, influence)


def psu_covariance(design, influence):
    """Stratified with-replacement PSU covariance for row-level linearized totals."""
    influence = np.asarray(influence, float)
    if influence.ndim != 2 or len(design) != len(influence) or not np.isfinite(influence).all():
        raise ValueError("Invalid row-level linearized totals")
    if design[["year", "state", "stratum", "psu"]].isna().any().any():
        raise ValueError("Missing survey design identifier")
    frame = pd.DataFrame(influence)
    for col in ("year", "state", "stratum", "psu"):
        frame[col] = design[col].to_numpy()
    totals = frame.groupby(["year", "state", "stratum", "psu"]).sum()
    cov = np.zeros((influence.shape[1], influence.shape[1]))
    for _, rows in totals.groupby(level=[0, 1, 2]):
        m = len(rows)
        if m < 2:
            raise ValueError("Singleton design stratum needs documented treatment")
        centered = rows.to_numpy() - rows.mean().to_numpy()
        cov += m / (m - 1) * centered.T @ centered
    return cov
