import numpy as np
import pandas as pd

from statistical_inference.survey import kish, ratios

from .io import table


def execute(out, cfg):
    rows = []
    warnings = []
    for year in cfg["cohort_harmonization"]["years"]:
        d = pd.read_parquet(f"data/processed/{year}.parquet")
        valid = pd.read_parquet(f"data/harmonized/{year}.parquet", columns=["source_row"])
        inside = d.source_row.isin(valid.source_row)
        for col in ("combined", "heart", "stroke"):
            ok = inside & d[col].notna()
            num = np.where(ok, d[col], 0.0)
            w = d.weight.to_numpy()
            est = (w @ num) / (w @ ok.to_numpy(dtype=float))
            try:
                _, cov = ratios(d, num[:, None], ok.to_numpy()[:, None])
                se = np.sqrt(cov[0, 0])
            except ValueError as exc:
                warnings.append({"year": year, "outcome": col, "reason": str(exc)})
                se = np.nan
            rows.append(
                {
                    "year": year,
                    "outcome": col,
                    "weighted_prevalence": est,
                    "linearization_se": se,
                    "eligible_n": int(ok.sum()),
                    "kish_weight_concentration": kish(w[ok]),
                }
            )
    table(out, "design_estimates", rows)
    if warnings:
        table(out, "design_limitations", warnings)


def joint(out, cfg):
    """Year-specific complete-case association using eligible rows in the full design."""
    from comorbidity.joint_binary_model import CELLS, fit, probabilities, standardized
    from statistical_inference.survey import psu_covariance

    rows, standardized_rows = [], []
    fields = ["age", "bmi", "general_health", "exercise", "smoking", "sex"]
    for year in cfg["cohort_harmonization"]["development"]:
        d = pd.read_parquet(f"data/processed/{year}.parquet")
        valid = pd.read_parquet(f"data/harmonized/{year}.parquet", columns=["source_row"])
        eligible = d.source_row.isin(valid.source_row) & d[
            [*fields, "combined", "heart", "stroke"]
        ].notna().all(axis=1)
        sub = d[eligible]
        w = sub.weight.to_numpy()
        z = sub[fields].to_numpy()
        z = (z - np.average(z, weights=w, axis=0)) / z.std(axis=0)
        x = np.column_stack([np.ones(len(sub)), sub.combined, z])
        designs = [x, x, x[:, :2]]
        theta, bread, report = fit(designs, sub.heart, sub.stroke, w)
        fitted = probabilities(theta, designs)
        idx = (sub.heart + 2 * sub.stroke).to_numpy(dtype=int)
        residual = CELLS[idx] - fitted @ CELLS
        scores = np.column_stack([v * residual[:, [j]] for j, v in enumerate(designs)])
        # The last column of the inverse information extracts the gamma_Y influence.
        lin = np.zeros((len(d), 1))
        lin[eligible, 0] = w * (scores @ bread[:, -1])
        se = np.nan
        variance_status = "stratified PSU linearization"
        try:
            se = np.sqrt(psu_covariance(d, lin)[0, 0])
        except ValueError as exc:
            variance_status = str(exc)
        rows.append(
            {
                "year": year,
                "n": len(sub),
                "gamma_status": theta[-1],
                "association_ratio": np.exp(theta[-1]),
                "log_ratio_se": se,
                "lower": np.exp(theta[-1] - 1.96 * se),
                "upper": np.exp(theta[-1] + 1.96 * se),
                "variance_status": variance_status,
                "condition_number": report["condition_number"],
            }
        )
        for status in (0, 1):
            ref = x.copy()
            ref[:, 1] = status
            standardized_rows.append(
                {"year": year, "status": status, **standardized(theta, [ref, ref, ref[:, :2]], w)}
            )
    table(out, "survey_joint_associations", rows)
    table(out, "survey_joint_standardized", standardized_rows)
