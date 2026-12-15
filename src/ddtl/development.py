from dataclasses import asdict

import joblib
import numpy as np
import pandas as pd

from calibration.monotone import select as select_calibration
from certification.dkw_envelopes import envelopes, radius
from certification.optimality_bounds import certify
from data_engineering.sources import digest
from empirical_process.conditional import operating
from statistical_inference.metrics import metrics, primary
from statistical_learning.models import select as select_model

from .io import table, write

GROUPS = ["18–39", "40–59", "60+"]


def development(cfg):
    c = cfg["cohort_harmonization"]
    if c["external"] in c["development"]:
        raise ValueError("External domain included in fitting configuration")
    d = pd.concat([pd.read_parquet(f"data/harmonized/{y}.parquet") for y in c["development"]])
    manifest = pd.read_parquet("data/partitions/development.parquet")
    if not set(manifest.year).issubset(c["development"]):
        raise ValueError("External rows in partition manifest")
    return manifest.merge(d, on=["year", "source_row"], validate="one_to_one")


def learning(out, cfg, architectures):
    d = development(cfg)
    c = cfg["cohort_harmonization"]
    feat, target = c["features"], c["response"]
    by = {k: f for k, f in d.groupby("partition")}
    histories = []
    calibrations = []
    for name in architectures:
        model, history = select_model(name, by["train"], by["tune"], feat, target, cfg["model_search"])
        histories.extend(history)
        table(out, "model_search", histories)
        raw = model.predict_proba(by["calibrate"][feat])[:, 1]
        cal, loss = select_calibration(raw, by["calibrate"][target], cfg["calibration"])
        calibrations.extend(
            {"architecture": name, "family": f, "oof_log_loss": v, "selected": f == cal.family}
            for f, v in loss.items()
        )
        table(out, "calibration_selection", calibrations)
        bundle = {
            "estimator": model,
            "calibration": cal,
            "features": feat,
            "target": target,
            "domains": c["development"],
        }
        joblib.dump(bundle, out / (name + ".joblib"))
        src = by["policy"]
        raw = model.predict_proba(src[feat])[:, 1]
        result = src[["year", "source_row", "group", target]].copy()
        result["raw"] = raw
        result["score"] = cal.predict(raw)
        result.to_parquet(out / (name + "_policy.parquet"), index=False)


def policy(out, cfg, training):
    c = cfg["cohort_harmonization"]
    decision = cfg["decision_constraints"]
    name = cfg["model_search"]["primary"]
    df = pd.read_parquet(training / (name + "_policy.parquet"))
    expected = development(cfg).query("partition=='policy'")
    keys = ["year", "source_row"]
    if set(map(tuple, df[keys].to_numpy())) != set(map(tuple, expected[keys].to_numpy())) or len(df) != len(
        expected
    ):
        raise ValueError("Policy score lineage mismatch")
    grid = np.linspace(0, 1, decision["grid_intervals"] + 1)
    if decision["all_negative"]:
        grid = np.r_[grid, np.nextafter(1.0, 2.0)]
    se, sp, n = operating(df.score, df.year, df.group, df[c["response"]], c["development"], GROUPS, grid)
    # Standardize specificity equally across domains, using each domain's own negative group mix.
    if (n[:, :, 0].sum(axis=1) == 0).any():
        raise ValueError("Reference specificity is undefined for a domain without negatives")
    mix = n[:, :, 0] / n[:, :, 0].sum(axis=1, keepdims=True)
    agg = (np.nan_to_num(sp) * mix[:, :, None]).sum(axis=1).mean(axis=0)
    ref = grid[np.abs(agg - decision["reference_specificity"]).argmin()]
    req = {k: decision[k] for k in ["a", "b", "delta", "penalty"]}
    req["ref"] = ref
    eps = radius(n, decision["alpha"])
    bands = envelopes(se, sp, eps)
    np.savez_compressed(out / "conditional.npz", grid=grid, se=se, sp=sp, n=n, epsilon=eps, **asdict(bands))
    status, lower, upper, gap = certify(grid, bands, req)
    result = {
        "status": status,
        "requirements": req,
        "lower": asdict(lower),
        "upper": asdict(upper),
        "gap": gap,
        "interpretation": "Conditional i.i.d. working model only. Complex survey sampling and fitted-score assumptions require separate assessment.",
        "training_path": str(training),
        "model_digest": digest(training / (name + ".joblib")),
        "score_digest": digest(training / (name + "_policy.parquet")),
        "thresholds": None,
        "matched": None,
    }
    if upper.indices is not None:
        k = np.array(upper.indices)
        achieved = np.mean((sp[:, np.arange(len(GROUPS)), k] * mix).sum(axis=1))
        result.update(thresholds=grid[k], matched=float(grid[np.argmin(np.abs(agg - achieved))]))
    write(out / "policy.json", result)
    return result


def evaluate(out, cfg, model_path, record, external=False):
    import json

    spec = json.loads(record.read_text())
    if digest(model_path) != spec["model_digest"]:
        raise ValueError("Frozen estimator checksum mismatch")
    if spec["thresholds"] is None:
        write(out / "evaluation.json", {"status": spec["status"], "returned": False})
        return
    bundle = joblib.load(model_path)
    c = cfg["cohort_harmonization"]
    if external:
        d = pd.read_parquet(f"data/harmonized/{c['external']}.parquet")
    else:
        d = development(cfg).query("partition=='internal'")
    if set(d.year) & set(bundle["domains"]) and external:
        raise ValueError("External evaluation domain overlaps training")
    s = bundle["calibration"].predict(bundle["estimator"].predict_proba(d[bundle["features"]])[:, 1])
    cut = d.group.astype(str).map(dict(zip(GROUPS, spec["thresholds"]))).to_numpy()
    y = d[c["response"]].to_numpy()
    a, b = s >= cut, s >= spec["matched"]
    table(out, "primary_contrasts", [primary(y, d.group, a, b, GROUPS, cfg["statistical_analysis"])])
    rows = []
    for label, pred in [("proposed", a), ("matched", b)]:
        for h in [None, *GROUPS]:
            mask = np.ones(len(d), bool) if h is None else (d.group == h).to_numpy()
            rows.append(dict(policy=label, group=h or "all", **metrics(y[mask], s[mask], pred[mask])))
    table(out, "heldout_performance", rows)
    d = d[["year", "source_row", "group", c["response"]]].copy()
    d["score"] = s
    d["proposed"] = a
    d["matched"] = b
    d.to_parquet(out / "decisions.parquet", index=False)
