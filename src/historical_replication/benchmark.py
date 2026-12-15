import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from data_engineering.sources import historical, multiplicity_tv
from ddtl.io import table
from statistical_inference.metrics import delong, holm, mcnemar, metrics
from statistical_learning.models import fit_model


def partitions(y, seed):
    train, hold = train_test_split(np.arange(len(y)), test_size=0.40, stratify=y, random_state=seed)
    val, test = train_test_split(hold, test_size=0.50, stratify=np.asarray(y)[hold], random_state=seed)
    return train, val, test


def threshold(y, s, grid):
    order = np.argsort(s)
    ix = np.searchsorted(s[order], grid)
    positives = len(y) - ix
    hits = np.r_[0, np.cumsum(np.asarray(y)[order])][-1] - np.r_[0, np.cumsum(np.asarray(y)[order])][ix]
    values = 2 * hits / np.maximum(1, positives + np.sum(y))
    return float(grid[np.argmax(values)])


def execute(out, cfg, architectures, extended=False):
    c = cfg["historical_replication"]
    frame, cross = historical(c)
    cross.to_csv(out / "response_crosswalk.csv")
    tv = multiplicity_tv(frame)
    d = frame.drop_duplicates()
    X = d[c["features"]]
    y = d.Diabetes_binary.astype(int)
    train, val, test = partitions(y, c["seed"])
    counts = {
        "initial": len(frame),
        "removed": len(frame) - len(d),
        "retained": len(d),
        "positive": int(y.sum()),
        "negative": int((y == 0).sum()),
        "train": len(train),
        "validation": len(val),
        "test": len(test),
    }
    table(
        out,
        "cohort",
        [
            {"quantity": k, "reported": c["targets"][k], "observed": v, "difference": v - c["targets"][k]}
            for k, v in counts.items()
        ],
    )
    table(out, "duplicate_shift", [{"TV": tv}])
    pd.DataFrame(
        {
            "source_row": d.index.to_numpy()[np.r_[train, val, test]],
            "partition": np.repeat(["train", "validation", "test"], [len(train), len(val), len(test)]),
        }
    ).to_parquet(out / "partitions.parquet")
    grid = np.linspace(
        c["threshold_min"],
        c["threshold_max"],
        round((c["threshold_max"] - c["threshold_min"]) / c["threshold_step"]) + 1,
    )
    rows = []
    cv = []
    scores = {}
    tests = []
    subgroup = []
    for name in architectures:
        strategies = ["none", "weight", "under", "smote"] if extended and name in ("xgb", "lr") else ["none"]
        for strategy in strategies:
            model = fit_model(name, X.iloc[train], y.iloc[train], c["seed"], strategy)
            vs = model.predict_proba(X.iloc[val])[:, 1]
            ts = model.predict_proba(X.iloc[test])[:, 1]
            t = threshold(y.iloc[val], vs, grid)
            for op, cut in [("validation_f1", t), ("default", 0.5)]:
                rows.append(
                    dict(
                        model=name,
                        strategy=strategy,
                        operating_point=op,
                        threshold=cut,
                        **metrics(y.iloc[test], ts, ts >= cut),
                    )
                )
            if strategy == "none":
                scores[name] = (ts, ts >= t)
                if name == "xgb":
                    joblib.dump(model, out / "xgb.joblib")
                    for group, mask in {
                        **{f"sex_{h}": X.Sex.iloc[test] == h for h in (0, 1)},
                        **{
                            f"age_{h}": pd.cut(X.Age.iloc[test], [0, 4, 8, 13], labels=False) == h
                            for h in range(3)
                        },
                    }.items():
                        subgroup.append(
                            dict(group=group, **metrics(y.iloc[test][mask], ts[mask], ts[mask] >= t))
                        )
            table(out, "historical_metrics", rows)
            print("historical fit", name, strategy, flush=True)
        if extended and name != "stack":
            for fold, (i, j) in enumerate(
                StratifiedKFold(c["folds"], shuffle=True, random_state=c["seed"]).split(train, y.iloc[train])
            ):
                model = fit_model(name, X.iloc[train[i]], y.iloc[train[i]], c["seed"])
                s = model.predict_proba(X.iloc[train[j]])[:, 1]
                cv.append(dict(model=name, fold=fold, **metrics(y.iloc[train[j]], s, s >= 0.5)))
            table(out, "cross_validation", cv)
    if "xgb" in scores:
        a, pa = scores["xgb"]
        for name, (b, pb) in scores.items():
            if name == "xgb":
                continue
            diff, se, p = delong(y.iloc[test], a, b)
            n10, n01, pm = mcnemar(y.iloc[test], pa, pb)
            tests.append(
                {
                    "comparator": name,
                    "auc_diff": diff,
                    "standard_error": se,
                    "delong_p": p,
                    "n10": n10,
                    "n01": n01,
                    "mcnemar_p": pm,
                }
            )
        if tests:
            for k in ("delong_p", "mcnemar_p"):
                for row, adj in zip(tests, holm([r[k] for r in tests])):
                    row[k + "_holm"] = adj
            table(out, "paired_tests", tests)
        table(out, "subgroup", subgroup)
    pf = pd.DataFrame({"source_row": d.index.to_numpy()[test], "y": y.iloc[test].to_numpy()})
    for name, (score, pred) in scores.items():
        pf[name] = score
        pf[name + "_decision"] = pred
    pf.to_parquet(out / "test_scores.parquet", index=False)
