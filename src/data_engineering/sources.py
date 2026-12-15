import hashlib
import json
import os
import shutil
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

KAGGLE = "https://www.kaggle.com/api/v1/datasets/download/alexteboul/diabetes-health-indicators-dataset"
YEARS = (2015, 2019, 2023)
BINARY = "diabetes_binary_health_indicators_BRFSS2015.csv"
SOURCE = {str(y): f"https://www.cdc.gov/brfss/annual_data/{y}/files/LLCP{y}XPT.zip" for y in YEARS}
SOURCE["historical"] = KAGGLE


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def raw_path(key):
    directory = Path("data/raw") / (f"BRFSS_{key}" if key != "historical" else "historical")
    return directory / "source.zip"


def acquire(key, local=None):
    dst = raw_path(key)
    dst.parent.mkdir(parents=True, exist_ok=True)
    manifest = Path("data/manifests") / f"{key}.json"
    if dst.exists() and manifest.exists():
        if json.loads(manifest.read_text())["sha256"] != digest(dst):
            raise ValueError(f"Raw checksum mismatch for {key}")
        return
    from tempfile import NamedTemporaryFile

    with NamedTemporaryFile(dir=dst.parent, delete=False) as tmp:
        tmpname = Path(tmp.name)
    try:
        with (
            (
                open(local, "rb")
                if local
                else urlopen(Request(SOURCE[key], headers={"User-Agent": "DDTL research"}), timeout=180)
            ) as f,
            tmpname.open("wb") as out,
        ):
            shutil.copyfileobj(f, out)
        with zipfile.ZipFile(tmpname) as z:
            if z.testzip() is not None:
                raise ValueError("ZIP member CRC mismatch")
            expected = BINARY if key == "historical" else f"LLCP{key}.XPT"
            if expected not in [x.strip().upper() if key != "historical" else x for x in z.namelist()]:
                raise ValueError(f"Missing expected member {expected}")
            info = {
                "source_url": SOURCE[key],
                "ingestion": "local" if local else "download",
                "sha256": digest(tmpname),
                "timestamp_utc": datetime.now(UTC).isoformat(),
                "members": z.namelist(),
                "bytes": tmpname.stat().st_size,
            }
        if manifest.exists() and json.loads(manifest.read_text())["sha256"] != info["sha256"]:
            raise ValueError(f"Retrieved {key} differs from recorded release")
        if dst.exists() and digest(dst) != info["sha256"]:
            raise ValueError("Existing archive differs")
        if not dst.exists():
            os.link(tmpname, dst)
        manifest.write_text(json.dumps(info, indent=2))
    finally:
        tmpname.unlink(missing_ok=True)


def historical(config):
    with zipfile.ZipFile(raw_path("historical")) as z:
        frame = pd.read_csv(z.open(BINARY))
        three = pd.read_csv(z.open("diabetes_012_health_indicators_BRFSS2015.csv"))
    if list(frame) != ["Diabetes_binary", *config["features"]] or len(frame) != config["targets"]["initial"]:
        raise ValueError("Historical file identity mismatch")
    if frame.isna().any().any() or not frame.Diabetes_binary.isin([0, 1]).all():
        raise ValueError("Missing value or invalid historical label")
    if not frame.iloc[:, 1:].equals(three.iloc[:, 1:]):
        raise ValueError("Cannot establish row-aligned response crosswalk")
    cross = pd.crosstab(three.Diabetes_012, frame.Diabetes_binary)
    return frame, cross


def recode(v, rule):
    if "valid" in rule:
        v = v.where(v.isin(rule["valid"]))
    if "valid_range" in rule:
        v = v.where(v.between(*rule["valid_range"]))
    coding = rule["coding"]
    if coding == "combined":
        return v.map({1: 1.0, 2: 0.0, 3: 0.0, 4: 1.0})
    if coding == "yes_no":
        return v.map({1: 1.0, 2: 0.0})
    if coding == "hundredths":
        return v / 100
    if coding == "positive":
        return v.where(v > 0)
    if coding != "identity":
        raise ValueError(f"Unknown coding {coding}")
    return v


def harmonize(year, cfg):
    ix = cfg["years"].index(year)
    rules = cfg["dictionary"]
    frames = []
    with zipfile.ZipFile(raw_path(str(year))) as z:
        member = next(s for s in z.namelist() if s.strip().upper() == f"LLCP{year}.XPT")
        with z.open(member) as f, pd.read_sas(f, format="xport", chunksize=4000) as reader:
            for chunk in reader:
                frames.append(pd.DataFrame({k: recode(chunk[v["source"][ix]], v) for k, v in rules.items()}))
    data = pd.concat(frames, ignore_index=True)
    data["source_row"] = np.arange(len(data))
    data["year"] = year
    data["group"] = pd.cut(data.age, [0, 4, 8, 13], labels=["18–39", "40–59", "60+"])
    return data


def feature_pattern(frame, features):
    # Store SHA-256 on canonical feature tuples for grouping across signed-zero/dtype variants.
    vals = frame[features].astype("float64").replace(-0.0, 0.0)
    unique = vals.drop_duplicates().copy()
    unique["pattern"] = [
        hashlib.sha256(np.asarray(row, dtype="<f8").tobytes()).hexdigest()
        for row in unique.itertuples(index=False, name=None)
    ]
    return vals.merge(unique, on=features, how="left", sort=False, validate="many_to_one").pattern.to_numpy()


def multiplicity_tv(frame):
    counts = frame.value_counts(dropna=False).to_numpy()
    return float(0.5 * np.abs(counts / counts.sum() - 1 / len(counts)).sum())
