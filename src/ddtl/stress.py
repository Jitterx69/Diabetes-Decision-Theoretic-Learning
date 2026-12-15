import joblib
import numpy as np
import pandas as pd

from certification.dkw_envelopes import Bands
from explainability.importance import margins

from .development import GROUPS, development
from .io import table
from .simulation import oracle, population, values


def scenario_truth(out, cfg):
    rows = []
    for scenario in cfg["scenarios"]:
        t, se, sp, req = population(cfg, scenario)
        ids = oracle(t)
        ok, value = values(Bands(se, se, sp, sp), ids, req, t)
        margin = []
        for k in ids:
            s = se[:, np.arange(2), k]
            v = sp[:, np.arange(2), k]
            margin.append(min(s.min() - req["a"], v.min() - req["b"], req["delta"] - np.ptp(s, axis=1).max()))
        margin = np.array(margin)
        optimum = value[ok].min() if ok.any() else np.nan
        optimal = ok & np.isclose(value, optimum, rtol=0, atol=1e-10)
        best_margin = margin[optimal].max() if optimal.any() else np.nan
        if scenario == "principal" and not best_margin > 0:
            raise ArithmeticError("Principal optimum lacks slack")
        if scenario == "boundary" and not abs(best_margin) < 1e-9:
            raise ArithmeticError("Boundary scenario mislabeled")
        if scenario == "no_interior" and (not ok.any() or margin.max() > 1e-9):
            raise ArithmeticError("No-interior case mislabeled")
        if scenario == "incompatible" and ok.any():
            raise ArithmeticError("Incompatible scenario has feasible policies")
        rows.append(
            {
                "scenario": scenario,
                "feasible": int(ok.sum()),
                "strict": int((margin > 1e-10).sum()),
                "max_margin": margin.max(),
                "optimum": optimum,
                "optimum_margin": best_margin,
            }
        )
    return table(out, "scenario_truth", rows)


def beta_distance(a, b):
    if np.isclose(a, b):
        return 0.0
    x = np.exp(np.log(b / a) / (a - b))
    return abs(x**a - x**b)


def stress(out, cfg):
    t, se, sp, req = population(cfg)
    ids = oracle(t)
    ok, val = values(Bands(se, se, sp, sp), ids, req, t)
    fixed = ids[np.argmin(np.where(ok, val, np.inf))]
    base = np.asarray(cfg["P"])
    neg = np.asarray(cfg["Q"])
    np.arange(len(fixed))
    rows = []
    for xp in [-0.4, -0.2, 0, 0.2, 0.4]:
        for xn in [-0.4, -0.2, 0, 0.2, 0.4]:
            P = base * np.exp(xp)
            Q = neg * np.exp(xn)
            s = 1 - t[fixed] ** P
            v = 1 - (1 - t[fixed]) ** Q
            rows.append(
                {
                    "xi_positive": xp,
                    "xi_negative": xn,
                    "policy_indices": str(fixed.tolist()),
                    "maximum_positive_KS": max(beta_distance(a, b) for a, b in zip(base.flat, P.flat)),
                    "maximum_negative_KS": max(beta_distance(a, b) for a, b in zip(neg.flat, Q.flat)),
                    "minimum_sensitivity": s.min(),
                    "minimum_specificity": v.min(),
                    "max_disparity": np.ptp(s, axis=1).max(),
                    "max_balanced_error": (1 - (s + v) / 2).max(),
                }
            )
    table(out, "beta_perturbations", rows)


def reliance(out, cfg, training, policy):
    import json

    from sklearn.metrics import average_precision_score

    from explainability.importance import stability

    spec = json.loads((policy / "policy.json").read_text())
    c = cfg["cohort_harmonization"]
    d = development(cfg).query("partition=='internal'")
    bundle = joblib.load(training / "xgb.joblib")
    features = bundle["features"]
    seed = cfg["statistical_analysis"]["explain_seed"]
    rows = []
    margin_rows = []
    for year, fr in d.groupby("year"):
        X = fr[features].copy()
        y = fr[c["response"]].to_numpy()
        raw = bundle["estimator"].predict_proba(X)[:, 1]
        cal = bundle["calibration"]
        s = cal.predict(raw)
        base = average_precision_score(y, s)
        group = fr.group.astype(str)
        cut = (
            None
            if spec["thresholds"] is None
            else group.map(dict(zip(GROUPS, spec["thresholds"]))).to_numpy()
        )
        for j, feat in enumerate(features):
            for rep in range(cfg["statistical_analysis"]["permutation_repeats"]):
                rng = np.random.default_rng(np.random.SeedSequence([seed, int(year), j, rep]))
                Xp = X.copy()
                Xp[feat] = rng.permutation(Xp[feat])
                score = cal.predict(bundle["estimator"].predict_proba(Xp)[:, 1])
                decision_change = np.nan if cut is None else np.mean((score >= cut) != (s >= cut))
                reassign = np.nan
                if feat == "age" and cut is not None:
                    reassign_cut = (
                        pd.cut(Xp.age, [0, 4, 8, 13], labels=GROUPS)
                        .astype(str)
                        .map(dict(zip(GROUPS, spec["thresholds"])))
                        .to_numpy()
                    )
                    reassign = np.mean((score >= reassign_cut) != (s >= cut))
                rows.append(
                    {
                        "year": year,
                        "feature": feat,
                        "repeat": rep,
                        "ap_decrease": base - average_precision_score(y, score),
                        "changed_fixed_group": decision_change,
                        "changed_with_reassignment": reassign,
                    }
                )
        if cut is not None:
            for g, t in zip(GROUPS, spec["thresholds"]):
                sub = s[group == g]
                m1, m2, mass = margins(sub, t, spec["matched"])
                margin_rows.append(
                    {
                        "year": year,
                        "group": g,
                        "threshold": t,
                        "comparator": spec["matched"],
                        "average_margin": m1.mean(),
                        "mean_margin_difference": (m1 - m2).mean(),
                        "disagreement_mass": mass,
                    }
                )
    frame = table(out, "permutation_domain", rows)
    table(out, "decision_margins", margin_rows)
    pivot = frame.groupby(["year", "feature"]).ap_decrease.mean().unstack("year")
    table(out, "domain_rank_stability", [stability(pivot.iloc[:, 0], pivot.iloc[:, 1], 3)])
    rows = []
    for year, f in frame.groupby("year"):
        m = f.pivot(index="feature", columns="repeat", values="ap_decrease")
        for j in m.columns[1:]:
            rows.append(dict(year=year, repeat=j, **stability(m.iloc[:, 0], m[j], 3)))
    table(out, "repeat_rank_stability", rows)
