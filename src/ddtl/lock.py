"""One-use external evaluation receipt, keyed to the study rather than a run ID."""

import json
import os
from pathlib import Path

from data_engineering.sources import digest

from .development import evaluate
from .io import write


def freeze(out, cfg, policy_file):
    spec = json.loads(policy_file.read_text())
    model = Path(spec["training_path"]) / (cfg["model_search"]["primary"] + ".joblib")
    c = cfg["cohort_harmonization"]
    sources = [
        model,
        policy_file,
        Path("data/partitions/development.parquet"),
        Path(f"data/harmonized/{c['external']}.parquet"),
        *sorted(Path("configs").glob("*.yaml")),
        *sorted(Path("src").rglob("*.py")),
    ]
    if digest(model) != spec["model_digest"]:
        raise ValueError("Model differs from policy fit")
    frozen = {
        "policy": str(policy_file),
        "model": str(model),
        "files": {str(p): digest(p) for p in sources},
        "endpoint": "paired minimum sensitivity projection and paired specificity equivalence",
        "scope": "Exploratory unweighted survey sample comparison under the recorded protocol",
    }
    lock = Path("data/partitions/external_freeze.json")
    write(out / "freeze.json", frozen)
    # Atomically install fully written file; concurrent freezes cannot replace it.
    os.link(out / "freeze.json", lock)
    return lock


def external(out, cfg):
    lock = Path("data/partitions/external_freeze.json")
    frozen = json.loads(lock.read_text())
    for f, sha in frozen["files"].items():
        if digest(f) != sha:
            raise ValueError(f"Frozen file changed: {f}")
    receipt = Path("data/partitions/external_access.json")
    with receipt.open("x") as stream:
        json.dump({"run": str(out), "freeze_sha256": digest(lock)}, stream)
    evaluate(out, cfg, Path(frozen["model"]), Path(frozen["policy"]), external=True)
