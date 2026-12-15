"""Verify saved result references without reading or evaluating any external scores."""

import json
from pathlib import Path

import pandas as pd

from data_engineering.sources import digest


def check_release():
    manifest = json.loads(Path("outputs/reports/result_manifest.json").read_text())
    for title, name in manifest["tables"].items():
        if not Path(name).is_file():
            raise FileNotFoundError(f"Missing source table for {title}: {name}")
    verified = []
    for fig in manifest["figures"]:
        meta = json.loads(Path(fig["manifest"]).read_text())
        source = Path(fig["source"])
        if digest(source) != meta["source_sha256"]:
            raise ValueError(f"Figure source digest mismatch for {source}")
        for ext in (".pdf", ".svg", ".png", ".tex"):
            if not source.with_suffix(ext).stat().st_size:
                raise ValueError(f"Empty figure export: {source.with_suffix(ext)}")
        verified.append(fig["number"])
    comparisons = pd.read_csv(manifest["tables"]["Analytical verification"])
    for key, rows in comparisons.groupby("problem"):
        if set(rows["solver"]) != {"enumeration", "MILP", "cumulative LP", "minimum cut"}:
            raise ValueError(f"Missing solver result for {key}")
        if not rows["status"].eq("optimal").all() or rows.objective.max() - rows.objective.min() > 1e-8:
            raise ValueError(f"Solver discrepancy for {key}")
    if not pd.read_csv(manifest["tables"]["Historical cohort replication"]).difference.eq(0).all():
        raise ValueError("Historical cohort counts differ from reference")
    return {
        "verified_figures": verified,
        "verified_tables": len(manifest["tables"]),
        "run_records": len(manifest["runs"]),
    }


if __name__ == "__main__":
    print(json.dumps(check_release(), indent=2))
