from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold


@dataclass
class Calibration:
    family: str
    parameters: object = None

    def predict(self, s):
        if self.family == "identity":
            return np.asarray(s)
        if self.family == "isotonic":
            return self.parameters.predict(s)
        a, b = self.parameters
        return expit(a * np.asarray(s) + b)


def fit(s, y, family, ridge):
    s, y = np.asarray(s), np.asarray(y)
    if len(np.unique(y)) < 2:
        raise ValueError("Calibration requires both classes")
    if family == "identity":
        return Calibration(family)
    if family == "isotonic":
        return Calibration(family, IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(s, y))
    if family != "sigmoid" or ridge < 0:
        raise ValueError("Unknown family or invalid penalty")

    def loss(theta):
        a, b = theta
        z = a * s + b
        residual = expit(z) - y
        return np.mean(np.logaddexp(0, z) - y * z) + ridge * a * a / 2, np.array(
            [np.mean(residual * s) + ridge * a, residual.mean()]
        )

    res = minimize(loss, [1.0, 0.0], jac=True, bounds=[(0, None), (None, None)], method="L-BFGS-B")
    if not res.success:
        raise ArithmeticError(res.message)
    return Calibration(family, res.x)


def select(s, y, cfg):
    s, y = np.asarray(s), np.asarray(y)
    cv = list(StratifiedKFold(cfg["folds"], shuffle=True, random_state=cfg["seed"]).split(s, y))
    losses = {}
    for family in cfg["families"]:
        pred = np.empty(len(s))
        for train, val in cv:
            pred[val] = fit(s[train], y[train], family, cfg["ridge"]).predict(s[val])
        losses[family] = log_loss(y, pred, labels=[0, 1])
    key = min(losses, key=losses.get)
    return fit(s, y, key, cfg["ridge"]), losses
