import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import chi2_contingency, norm

from data_engineering.sources import historical
from ddtl.io import table, write

from .joint_binary_model import fit, standardized

ADJUST = ["Age", "Sex", "BMI", "HighBP", "HighChol", "Smoker", "PhysActivity"]


def execute(out, cfg):
    d = historical(cfg["historical_replication"])[0].drop_duplicates()
    y = d.Diabetes_binary.to_numpy()
    z = d[ADJUST].astype(float)
    z = (z - z.mean()) / z.std()
    design = np.column_stack([np.ones(len(d)), y, z])
    rows = []
    ages = []
    q = norm.ppf(1 - cfg["statistical_analysis"]["alpha"] / 2)
    for key in ["HeartDiseaseorAttack", "Stroke"]:
        v = d[key].to_numpy()
        cells = pd.crosstab(y, v).reindex(index=[0, 1], columns=[0, 1], fill_value=0).to_numpy()
        a, b, c, e = cells.ravel()
        raw = a * float(e) / (b * c)
        sd = np.sqrt((1 / cells).sum())
        model = sm.GLM(v, design, family=sm.families.Binomial()).fit()
        for kind, coef, se in [("crude", np.log(raw), sd), ("adjusted", model.params[1], model.bse[1])]:
            rows.append(
                {
                    "outcome": key,
                    "estimate": kind,
                    "odds_ratio": np.exp(coef),
                    "lower": np.exp(coef - q * se),
                    "upper": np.exp(coef + q * se),
                    "pearson_p": chi2_contingency(cells, correction=False).pvalue,
                }
            )
        for (age, status), f in d.groupby(
            [pd.cut(d.Age, [0, 4, 8, 13], labels=["18–39", "40–59", "60+"]), d.Diabetes_binary], observed=True
        ):
            ages.append(
                {
                    "outcome": key,
                    "age": age,
                    "recorded_status": status,
                    "n": len(f),
                    "prevalence": f[key].mean(),
                }
            )
    table(out, "marginal_associations", rows)
    table(out, "age_prevalence", ages)
    inter = design[:, :2]
    designs = [design, design, inter]
    theta, cov, diagnostics = fit(designs, d.HeartDiseaseorAttack, d.Stroke)
    se = np.sqrt(cov[-1, -1])
    write(
        out / "joint_fit.json",
        {
            "coefficients": theta,
            "covariance": cov,
            "diagnostics": diagnostics,
            "association_ratio": np.exp(theta[-1]),
            "lower": np.exp(theta[-1] - q * se),
            "upper": np.exp(theta[-1] + q * se),
            "design": "H and S: intercept, recorded status, standardized adjustment set. Interaction: intercept and status. Provisional until manuscript verified.",
        },
    )
    std = []
    for status in (0, 1):
        x = design.copy()
        x[:, 1] = status
        std.append(dict(status=status, **standardized(theta, [x, x, x[:, :2]])))
    table(out, "standardized", std)
    table(out, "standardized_difference", [{k: std[1][k] - std[0][k] for k in std[0] if k != "status"}])
