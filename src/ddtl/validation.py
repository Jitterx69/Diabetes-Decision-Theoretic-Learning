import numpy as np


def validate(configs):
    hist = configs["historical_replication"]
    c = configs["cohort_harmonization"]
    m = configs["monte_carlo"]
    dec = configs["decision_constraints"]
    cal = configs["calibration"]
    infer = configs["statistical_analysis"]

    def require(condition, message):
        if not condition:
            raise ValueError(message)

    require(
        set(c["years"]) == set(c["development"]) | {c["external"]} and c["external"] not in c["development"],
        "Invalid survey domains",
    )
    require(
        c["response"] in c["dictionary"] and c["response"] not in c["features"],
        "Response leakage or missing definition",
    )
    require(
        set(c["features"]).issubset(c["dictionary"]) and len(set(c["features"])) == len(c["features"]),
        "Invalid feature list",
    )
    require(
        all(len(v["source"]) == len(c["years"]) for v in c["dictionary"].values()), "Incomplete crosswalk"
    )
    f = list(c["partition_fractions"].values())
    require(min(f) > 0 and np.isclose(sum(f), 1), "Invalid split fractions")
    require(
        0 < hist["threshold_step"] <= hist["threshold_max"] - hist["threshold_min"] and hist["folds"] >= 2,
        "Invalid historical search",
    )
    require(
        0 < dec["alpha"] < 1 and dec["grid_intervals"] >= 1 and dec["penalty"] >= 0,
        "Invalid certification parameters",
    )
    require(
        all(0 <= dec[k] <= 1 for k in ("a", "b", "delta", "reference_specificity")),
        "Invalid operating requirements",
    )
    require(
        cal["folds"] >= 2
        and cal["ridge"] >= 0
        and set(cal["families"]) <= {"identity", "sigmoid", "isotonic"},
        "Invalid calibration protocol",
    )
    require(
        0 < infer["sensitivity_budget"]
        and 0 < infer["specificity_budget"]
        and infer["sensitivity_budget"] + infer["specificity_budget"] <= infer["alpha"],
        "Invalid joint inference budget",
    )
    require(
        np.shape(m["P"]) == np.shape(m["Q"]) == (2, 2) and min(np.min(m["P"]), np.min(m["Q"])) > 0,
        "Invalid beta score laws",
    )
    for profile in m["profiles"].values():
        require(
            profile["replications"] > 0
            and min(profile["samples"]) > 0
            and all(0 < a < 1 for a in profile["alphas"]),
            "Invalid simulation profile",
        )
    require(0 < configs["model_search"]["max_candidates"] <= 30, "Invalid hyperparameter search budget")
