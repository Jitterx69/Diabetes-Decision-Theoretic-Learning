import joblib
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr
from sklearn.inspection import permutation_importance

from data_engineering.sources import historical
from ddtl.io import table, write


def stability(a, b, k):
    aa = set(np.argsort(-np.asarray(a), kind="stable")[:k])
    bb = set(np.argsort(-np.asarray(b), kind="stable")[:k])
    return {
        "spearman": spearmanr(a, b).statistic,
        "kendall": kendalltau(a, b).statistic,
        "jaccard": len(aa & bb) / len(aa | bb),
    }


def margins(score, t1, t2):
    return (
        np.asarray(score) - t1,
        np.asarray(score) - t2,
        np.mean((np.asarray(score) >= min(t1, t2)) & (np.asarray(score) < max(t1, t2))),
    )


def execute(out, cfg, training):
    import shap

    d = historical(cfg["historical_replication"])[0]
    split = pd.read_parquet(training / "partitions.parquet")
    ids = split.query("partition=='test'").source_row
    test = d.loc[ids, cfg["historical_replication"]["features"]]
    y = d.loc[ids, "Diabetes_binary"]
    c = cfg["statistical_analysis"]
    rng = np.random.default_rng(c["explain_seed"])
    sample = np.sort(rng.choice(len(test), min(c["shap_sample"], len(test)), replace=False))
    model = joblib.load(training / "xgb.joblib")
    x = model.named_steps["impute"].transform(test.iloc[sample])
    explainer = shap.TreeExplainer(
        model.named_steps["model"], feature_perturbation="tree_path_dependent", model_output="raw"
    )
    values = explainer.shap_values(x)
    pd.DataFrame(values, index=test.index[sample], columns=test.columns).to_parquet(
        out / "local_shap.parquet"
    )
    importance = permutation_importance(
        model,
        test,
        y,
        scoring="average_precision",
        n_repeats=c["permutation_repeats"],
        random_state=c["explain_seed"],
        n_jobs=1,
    )
    mean = np.mean(np.abs(values), axis=0)
    table(
        out,
        "importance",
        {
            "feature": test.columns,
            "mean_abs_shap": mean,
            "permutation": importance.importances_mean,
            "permutation_sd": importance.importances_std,
        },
    )
    table(out, "stability", [stability(mean, importance.importances_mean, 5)])
    rows = []
    for h in range(3):
        mask = pd.cut(test.Age.iloc[sample], [0, 4, 8, 13], labels=False).to_numpy() == h
        rows.extend(
            {"group": h, "feature": f, "mean_abs_shap": v}
            for f, v in zip(test.columns, np.abs(values[mask]).mean(axis=0))
        )
    table(out, "age_importance", rows)
    write(
        out / "convention.json",
        {
            "scale": "XGBoost raw log odds",
            "dependence": "tree_path_dependent",
            "background": "training tree path cover",
            "seed": c["explain_seed"],
            "rows": len(sample),
            "permutation_metric": "average precision on historical held-out sample",
        },
    )
