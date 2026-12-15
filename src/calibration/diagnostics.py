import numpy as np
import statsmodels.api as sm
from scipy.special import logit
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from ddtl.io import table

from .monotone import fit


def summarize(y, s, bins):
    p = np.asarray(s, dtype=np.float64)
    y = np.asarray(y)
    b = np.minimum((p * bins).astype(int), bins - 1)
    n = np.bincount(b, minlength=bins)
    residual = np.bincount(b, weights=p - y, minlength=bins)
    slope = intercept = np.nan
    if np.unique(p).size > 1 and np.unique(y).size > 1:
        lp = logit(np.clip(p, 1e-12, 1 - 1e-12))
        model = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit()
        intercept, slope = model.params
    return {
        "n": len(y),
        "brier": brier_score_loss(y, p),
        "log_loss": log_loss(y, p, labels=[0, 1]),
        "ece": abs(residual).sum() / len(y),
        "occupied_bins": int((n > 0).sum()),
        "joint_intercept": intercept,
        "joint_slope": slope,
        "unique_scores": len(np.unique(p)),
        "roc_auc": roc_auc_score(y, p) if np.unique(y).size == 2 else np.nan,
        "average_precision": average_precision_score(y, p) if y.any() else np.nan,
    }


def execute(out, cfg, training):
    import joblib

    from ddtl.development import development

    d = development(cfg)
    c = cfg["cohort_harmonization"]
    name = cfg["model_search"]["primary"]
    model = joblib.load(training / (name + ".joblib"))["estimator"]
    cal = d[d.partition == "calibrate"]
    pol = d[d.partition == "policy"]
    raw = model.predict_proba(cal[c["features"]])[:, 1]
    raw_eval = model.predict_proba(pol[c["features"]])[:, 1]
    rows = []
    for family in cfg["calibration"]["families"]:
        mapper = fit(raw, cal[c["response"]], family, cfg["calibration"]["ridge"])
        score = mapper.predict(raw_eval)
        for domain in [None, *c["development"]]:
            for group in [None, "18–39", "40–59", "60+"]:
                keep = np.ones(len(pol), bool)
                if domain is not None:
                    keep &= (pol.year == domain).to_numpy()
                if group is not None:
                    keep &= (pol.group == group).to_numpy()
                rows.append(
                    {
                        "family": family,
                        "domain": domain or "all",
                        "group": group or "all",
                        **summarize(pol.loc[keep, c["response"]], score[keep], cfg["calibration"]["bins"]),
                    }
                )
    table(out, "calibration_diagnostics", rows)
