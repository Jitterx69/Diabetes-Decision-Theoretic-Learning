import json
from pathlib import Path

import pandas as pd

from .io import table, write


def latest(command, profile=None):
    candidates = []
    paths = list(Path("outputs/runs", command).glob("*/metadata.json"))
    if command == "data-integrity":
        paths.extend(Path("outputs/runs/harmonize").glob("*/metadata.json"))
    for path in paths:
        m = json.loads(path.read_text())
        if m["status"] == "completed" and (profile is None or m["profile"] == profile):
            candidates.append((m["finished"], path.parent))
    if not candidates:
        raise FileNotFoundError(f"No completed {command} run for {profile or 'any profile'}")
    return max(candidates)[1]


def comparison(out, hist):
    source = pd.read_csv("experiments/E01_historical_replication/manuscript_tables.csv")
    measured = (
        pd.read_csv(hist / "historical_metrics.csv")
        .query("strategy=='none' and operating_point=='validation_f1'")
        .set_index("model")
    )
    names = {
        "Logistic Regression": "lr",
        "Decision Tree": "tree",
        "Random Forest": "rf",
        "XGBoost": "xgb",
        "LightGBM": "lgb",
        "Hybrid Stacking": "stack",
        "Stacking": "stack",
        "MLP": "mlp",
        "Neural Network (MLP)": "mlp",
        "Stacking Ensemble": "stack",
    }
    fields = {
        "Accuracy": "accuracy",
        "Precision": "precision",
        "Recall": "sensitivity",
        "F1-score": "f1",
        "ROC-AUC": "roc_auc",
        "PR-AUC": "average_precision",
        "Thr.": "threshold",
    }
    rows = []
    for _, r in source[source.table.isin([1, 2])].iterrows():
        name = names.get(r.row_label)
        field = fields.get(r.field)
        observed = measured.loc[name, field] if r.table == 2 and name in measured.index and field else None
        target = float(r.manuscript_value)
        rows.append(
            {
                "configuration": r.configuration,
                "model": r.row_label,
                "metric": r.field,
                "reported": target,
                "computed": observed,
                "absolute_discrepancy": abs(observed - target) if observed is not None else None,
                "relative_discrepancy": abs(observed - target) / abs(target)
                if observed is not None and target
                else None,
                "status": "original configuration unspecified"
                if r.table == 1
                else ("computed" if observed is not None else "unavailable"),
                "interpretation": "Split order, PR integration and historical software versions unresolved"
                if r.table == 2
                else "Reported only",
            }
        )
    return table(out, "historical_comparison", rows)


def report(out):
    directory = Path("outputs/reports")
    directory.mkdir(exist_ok=True)
    runs = []
    sections = [
        "# Research results",
        "Cross-sectional classification and comorbidity associations. Figures and tables refer to the recorded survey responses.",
    ]
    for f in sorted(Path("outputs/runs").glob("*/*/metadata.json")):
        m = json.loads(f.read_text())
        if m["status"] == "running":
            continue
        runs.append(
            {
                "command": f.parents[1].name,
                "profile": m["profile"],
                "status": m["status"],
                "classification": m["classification"],
                "path": str(f.parent),
                "error": m.get("error"),
                "config_sha256": m["config_sha256"],
            }
        )
    specs = [
        ("Analytical verification", "analytical", "solver_results.csv"),
        ("Historical cohort replication", "historical", "cohort.csv"),
        ("Historical extended benchmark", "historical", "historical_metrics.csv"),
        ("Survey cohort flow", "data-integrity", "cohort_flow.csv"),
        ("Calibration selection", "train", "calibration_selection.csv"),
        ("Calibration on the policy sample", "calibration", "calibration_diagnostics.csv"),
        ("Feature availability", "feature-sensitivity", "feature_sensitivity.csv"),
        ("Stratified survey comorbidity association", "survey-joint", "survey_joint_associations.csv"),
        ("Held-out internal contrasts", "internal", "primary_contrasts.csv"),
        ("Locked external contrasts", "external", "primary_contrasts.csv"),
        ("Constraint ablations", "ablation", "ablations.csv"),
        ("Historical explanation agreement", "explain", "stability.csv"),
        ("Comorbidity associations", "comorbidity", "marginal_associations.csv"),
        ("Joint standardized prevalence", "comorbidity", "standardized.csv"),
    ]
    paths = {}
    for title, cmd, filename in specs:
        sections.append("## " + title)
        try:
            src = latest(cmd) / filename
        except FileNotFoundError:
            sections.append("Unavailable. See the experiment registry.")
            continue
        if not src.exists():
            sections.append("Unavailable for this run.")
            continue
        paths[title] = str(src)
        d = pd.read_csv(src)
        if cmd == "historical" and filename == "historical_metrics.csv":
            d = d.query("strategy=='none' and operating_point=='validation_f1'")[
                ["model", "threshold", "n", "roc_auc", "average_precision", "f1"]
            ]
        if cmd == "calibration":
            d = d.query("domain=='all' and group=='all'")
        sections.extend([d.to_markdown(index=False, floatfmt=".6g"), f"Source: `{src}`"])
    hist = latest("historical")
    comparison(out, hist)
    cert = latest("optimize") / "policy.json"
    s = json.loads(cert.read_text())
    sections += [
        "## Development policy",
        f"Model-based feasibility status: {s['status']}. Thresholds: {s['thresholds']}. Matched global threshold: {s['matched']}. Lower and upper objective bounds: {s['lower']['objective']} and {s['upper']['objective']}.",
        f"Source: `{cert}`",
        "## Interpretation",
        "Historical Diabetes_binary codes all 4,631 publisher-designated prediabetes records as negative. The raw survey analysis explicitly includes response codes 1 and 4 in its positive class. Estimate comparisons use the stated outcome for each cohort.",
        "AP denotes average precision. The historical manuscript does not specify its PR integration convention. DKW brackets describe a conditional independent-sampling working model. Paired held-out intervals describe the unweighted sample model. The comorbidity estimates are observational.",
        "## Machine-readable artifacts",
        "Every run directory contains its configuration and environment. The result manifest lists completed and failed attempts. See the registry and mathematical audit for outstanding protocol decisions.",
    ]
    paths["development_policy"] = str(cert)
    for cmd, key in [("monte-carlo", "simulation_summary.csv"), ("benchmark", "benchmark_summary.csv")]:
        p = latest(cmd, "publication") / key
        sections += ["## " + cmd, f"Publication-profile measurements and event denominators are in `{p}`."]
        paths[cmd] = str(p)
    sections.append("## Repeated-sampling results")
    sim = pd.read_csv(paths["monte-carlo"]).query("scenario == 'principal' and n == 2000 and alpha == 0.05")
    sections.append(
        sim[["event", "trials", "events", "frequency", "ci_lower", "ci_upper"]].to_markdown(
            index=False, floatfmt=".5g"
        )
    )
    sections.append(
        f"Source: `{paths['monte-carlo']}`. Exact binomial intervals describe simulation uncertainty. The grid coverage event concerns the finite decision family."
    )
    full = latest("full-cdf", "publication") / "full_cdf_coverage.csv"
    continuous = pd.read_csv(full).query("n == 2000 and alpha == 0.05")
    sections += [
        continuous.to_markdown(index=False, floatfmt=".5g"),
        f"Source: `{full}`. Coverage here is simultaneous over all real thresholds.",
    ]
    paths["full_CDF"] = str(full)
    paths["historical_comparison"] = str(out / "historical_comparison.csv")
    paths["response_crosswalk"] = str(hist / "response_crosswalk.csv")
    sections.append("## Figures and corresponding numerical data")
    figdir = latest("figures")
    figures = []
    for manifest in sorted(figdir.glob("figure[0-9][0-9].json")):
        metadata = json.loads(manifest.read_text())
        figures.append(
            {
                "number": manifest.stem[-2:],
                "experiment": metadata["experiment"],
                "classification": metadata["classification"],
                "source": str(figdir / metadata["source"]),
                "pdf": str(manifest.with_suffix(".pdf")),
                "manifest": str(manifest),
            }
        )
    sections.append(pd.DataFrame(figures)[["number", "experiment", "source"]].to_markdown(index=False))
    body = "\n\n".join(sections) + "\n"
    for dest in (out, directory):
        (dest / "RESEARCH_RESULTS.md").write_text(body)
        write(dest / "result_manifest.json", {"runs": runs, "tables": paths, "figures": figures})
