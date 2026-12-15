"""Secondary analyses preserve the primary split and the original fitted policy."""

from copy import deepcopy

import pandas as pd

from data_engineering.partitions import assign
from ddtl.development import development, learning, policy
from statistical_inference.metrics import metrics

from .io import table


def partitions(out, cfg):
    c = cfg["cohort_harmonization"]
    dev = pd.concat(
        [pd.read_parquet(f"data/harmonized/{y}.parquet") for y in c["development"]], ignore_index=True
    )
    rows = []
    for mode in ("preserve", "exact", "grouped"):
        split = assign(dev, {**c, "duplicate_policy": mode})
        if mode == "grouped" and split.groupby("pattern").partition.nunique().max() != 1:
            raise ValueError("A feature pattern crosses partitions")
        for (e, g, part), fr in split.groupby(["year", "group", "partition"], observed=True):
            rows.append(
                {
                    "mode": mode,
                    "year": e,
                    "group": g,
                    "partition": part,
                    "n": len(fr),
                    "positive": int(fr[c["response"]].sum()),
                    "prevalence": fr[c["response"]].mean(),
                }
            )
    table(out, "duplicate_sensitivity", rows)


def feature_sets(out, cfg):
    results = []
    for label, features in cfg["sensitivity"]["features"].items():
        c = deepcopy(cfg)
        c["cohort_harmonization"]["features"] = features
        directory = out / label
        directory.mkdir()
        learning(directory, c, [c["model_search"]["primary"]])
        spec = policy(directory, c, directory)
        results.append(
            {
                "feature_set": label,
                "features": ", ".join(features),
                "status": spec["status"],
                "lower": spec["lower"]["objective"],
                "upper": spec["upper"]["objective"],
                "gap": spec["gap"],
            }
        )
    table(out, "feature_sensitivity", results)


def demographic_audit(out, cfg, heldout):
    d = development(cfg).query("partition=='internal'")
    decisions = pd.read_parquet(heldout / "decisions.parquet")
    d = d.merge(
        decisions[["year", "source_row", "score", "proposed", "matched"]],
        on=["year", "source_row"],
        validate="one_to_one",
    )
    rows = []
    for part in (["sex"], ["group", "sex"], ["year", "group"]):
        for key, fr in d.groupby(part, dropna=False, observed=True):
            for method in ["proposed", "matched"]:
                rows.append(
                    {
                        "partition": " × ".join(part),
                        "category": " / ".join(map(str, key)),
                        "policy": method,
                        **metrics(fr.combined, fr.score, fr[method]),
                    }
                )
    table(out, "secondary_subgroups", rows)
