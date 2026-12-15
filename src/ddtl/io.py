import hashlib
import json
import platform
import subprocess
import uuid
from contextlib import contextmanager
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from data_engineering.sources import digest


def config(name):
    with open(Path("configs") / (name + ".yaml")) as f:
        value = yaml.safe_load(f)
    if not isinstance(value, dict):
        raise TypeError(f"Expected configuration mapping in {name}")
    return value


def serial(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, Path):
        return str(v)
    raise TypeError(type(v).__name__)


def write(path, data):
    tmp = path.with_suffix("." + uuid.uuid4().hex + ".tmp")
    tmp.write_text(json.dumps(data, default=serial, allow_nan=False, indent=2))
    tmp.replace(path)


def table(directory, name, records):
    df = pd.DataFrame(records)
    df.to_csv(directory / (name + ".csv"), index=False)
    (directory / (name + ".md")).write_text(df.to_markdown(index=False) + "\n")
    (directory / (name + ".tex")).write_text(df.to_latex(index=False, escape=True, float_format="%.6g"))
    return df


def environment():
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "commit": git.stdout.strip() or None,
        "packages": {dist.metadata["Name"]: dist.version for dist in metadata.distributions()},
        "source_tree_sha256": hashlib.sha256(
            "".join(f"{p}:{digest(p)}\n" for p in sorted(Path("src").rglob("*.py"))).encode()
        ).hexdigest(),
    }


@contextmanager
def run(command, profile, classification, options=None):
    settings = {p.stem: config(p.stem) for p in sorted(Path("configs").glob("*.yaml"))}
    from .validation import validate

    validate(settings)
    full = {"command": command, "profile": profile, "configurations": settings, "options": options or {}}
    sha = hashlib.sha256(json.dumps(full, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    root = Path("outputs/runs") / command / (sha[:12] + "-" + uuid.uuid4().hex[:8])
    root.mkdir(parents=True)
    write(root / "config.json", full)
    meta = {
        "classification": classification,
        "status": "running",
        "profile": profile,
        "config_sha256": sha,
        "started": datetime.now(UTC).isoformat(),
        "environment": environment(),
        "data_manifests": {p.name: json.loads(p.read_text()) for p in Path("data/manifests").glob("*.json")},
        "partition_checksums": {p.name: digest(p) for p in Path("data/partitions").glob("*.parquet")},
    }
    write(root / "metadata.json", meta)
    try:
        yield root, settings
    except BaseException as exc:
        meta.update(status="failed", classification="Failed experiment", error=repr(exc))
        raise
    else:
        meta["status"] = "completed"
    finally:
        meta["finished"] = datetime.now(UTC).isoformat()
        write(root / "metadata.json", meta)
        print(root, flush=True)
