from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from certification.dkw_envelopes import sample_requirement
from ddtl.io import table

from .sources import feature_pattern, harmonize, multiplicity_tv


def assign(frame, cfg):
    fractions = cfg["partition_fractions"]
    if not np.isclose(sum(fractions.values()), 1) or min(fractions.values()) <= 0:
        raise ValueError("Invalid partition proportions")
    if frame.year.isin([cfg["external"]]).any():
        raise ValueError("Development split contains an external domain")
    d = frame.copy()
    target = cfg["response"]
    features = cfg["features"]
    mode = cfg["duplicate_policy"]
    if mode == "exact":
        d = d.drop_duplicates(["year", *features, target])
    elif mode not in ("grouped", "preserve"):
        raise ValueError("Invalid duplicate treatment")
    if mode == "grouped":
        d["pattern"] = feature_pattern(d, features)
        # Use stable hash intervals to preserve all feature-pattern multiplicities.
        u = d.pattern.str.slice(0, 13).map(lambda x: int(x, 16) / 16**13)
        d["partition"] = np.asarray(list(fractions))[
            np.searchsorted(np.cumsum(list(fractions.values())), u, side="right")
        ]
    else:
        remain = d.index.to_numpy()
        d["partition"] = ""
        remaining = 1.0
        for name, f in list(fractions.items())[:-1]:
            labels = d.loc[remain, ["year", "group", target]].astype(str).agg("|".join, axis=1)
            selected, remain = train_test_split(
                remain, train_size=f / remaining, stratify=labels, random_state=cfg["partition_seed"]
            )
            d.loc[selected, "partition"] = name
            remaining -= f
        d.loc[remain, "partition"] = list(fractions)[-1]
    if d.duplicated(["year", "source_row"]).any() or d.partition.eq("").any():
        raise ValueError("Non-disjoint or missing row lineage")
    return d


def prepare(out, cfgs):
    cfg = cfgs["cohort_harmonization"]
    dfs = []
    flows = []
    missing = []
    demo = []
    dup = []
    states = []
    for year in cfg["years"]:
        path = Path(f"data/processed/{year}.parquet")
        # Recompute transformations whenever this stage is invoked.
        d = harmonize(year, cfg)
        d.to_parquet(path, index=False)
        states.append(set(d.loc[d.state.between(1, 56), "state"].unique()))
        dfs.append(d)
    common = set.intersection(*states)
    for d in dfs:
        year = int(d.year.iloc[0])
        for col in d:
            missing.append(
                {"year": year, "variable": col, "missing": int(d[col].isna().sum()), "total": len(d)}
            )
        geo = d[d.state.isin(common)]
        valid = geo.dropna(subset=[cfg["response"], "group"])
        flows.append(
            {
                "year": year,
                "raw": len(d),
                "shared_geography": len(geo),
                "retained": len(valid),
                "positive": int(valid[cfg["response"]].sum()),
                "states": len(common),
            }
        )
        for (g, s), fr in valid.groupby(["group", "sex"], observed=True, dropna=False):
            demo.append(
                {"year": year, "age": g, "sex": s, "n": len(fr), "prevalence": fr[cfg["response"]].mean()}
            )
        key = valid[[*cfg["features"], cfg["response"]]]
        dup.append(
            {
                "year": year,
                "rows": len(key),
                "unique_analysis_rows": len(key.drop_duplicates()),
                "TV": multiplicity_tv(key),
            }
        )
        valid.to_parquet(f"data/harmonized/{year}.parquet", index=False)
    table(out, "cohort_flow", flows)
    table(out, "missingness", missing)
    table(out, "subgroups", demo)
    table(out, "multiplicity", dup)
    dev = pd.concat(
        [pd.read_parquet(f"data/harmonized/{y}.parquet") for y in cfg["development"]], ignore_index=True
    )
    d = assign(dev, cfg)
    cols = ["year", "source_row", "partition"] + (["pattern"] if "pattern" in d else [])
    counts = d.groupby(["year", "group", cfg["response"], "partition"], observed=True).size()
    ix = pd.MultiIndex.from_product(
        [cfg["development"], ["18–39", "40–59", "60+"], [0.0, 1.0], list(cfg["partition_fractions"])],
        names=counts.index.names,
    )
    counts = counts.reindex(ix, fill_value=0).rename("n").reset_index()
    margin = cfgs["statistical_analysis"]["adequacy_margin"]
    need = sample_requirement(len(cfg["development"]), 3, cfgs["decision_constraints"]["alpha"], margin)
    counts["sufficient_n"] = need
    counts["adequacy_ratio"] = (
        counts.n
        * margin**2
        / (8 * np.log(4 * len(cfg["development"]) * 3 / cfgs["decision_constraints"]["alpha"]))
    )
    table(out, "stratum_counts", counts)
    d[cols].to_parquet("data/partitions/development.parquet", index=False)
    d[cols].to_parquet(out / "partitions.parquet", index=False)
