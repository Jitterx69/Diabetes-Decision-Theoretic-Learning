import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from calibration.monotone import fit
from ddtl.analytical import analytical
from ddtl.io import config
from ddtl.lock import external
from ddtl.smoke import smoke
from decision_optimization.comparators import minimum_relaxation, randomized
from statistical_inference.survey import kish, ratios
from statistical_learning.models import estimator


def test_nonnegative_slope_preserves_auc():
    s = np.linspace(0.01, 0.99, 80)
    y = np.tile([0, 0, 0, 1, 0, 1, 1, 1], 10)
    cal = fit(s, y, "sigmoid", 0.001)
    assert cal.parameters[0] > 0
    assert roc_auc_score(y, s) == pytest.approx(roc_auc_score(y, cal.predict(s)))


def test_heldout_scaling_and_stacking_protocol():
    X = np.arange(80).reshape(-1, 1)
    y = np.arange(80) % 2
    lr = estimator("lr").fit(X[:60], y[:60])
    lr.predict_proba(X[60:])
    assert lr.named_steps["scale"].mean_[0] == pytest.approx(X[:60].mean())
    stack = estimator("stack")
    splits = list(stack.cv.split(X, y))
    assert np.array_equal(np.sort(np.concatenate([b for _, b in splits])), np.arange(80))
    assert all(set(a).isdisjoint(b) for a, b in splits)
    assert len(stack.estimators) == 3 and stack.stack_method == "predict_proba"


def test_comparators(fixture):
    p = fixture[0]
    se = p.se.mean(axis=0)
    sp = p.sp.mean(axis=0)
    weights = randomized(se, sp, np.ones((2, 2)))
    np.testing.assert_allclose(weights.sum(axis=1), 1)
    for v in (se, sp):
        assert np.ptp((weights * v).sum(axis=1)) < 1e-8
    assert minimum_relaxation(p) == (0.0, 0.0)


def test_survey_variance_and_singletons():
    d = pd.DataFrame(
        {
            "weight": [1, 1, 1, 1],
            "year": [1] * 4,
            "state": [1] * 4,
            "stratum": [0, 0, 1, 1],
            "psu": [0, 1, 2, 3],
        }
    )
    num = np.array([[1.0], [0], [0], [1]])
    den = np.ones_like(num)
    mean, cov = ratios(d, num, den)
    assert mean[0] == 0.5 and cov[0, 0] == pytest.approx(0.125)
    assert kish(d.weight) == 4
    with pytest.raises(ValueError, match="Singleton"):
        ratios(d.iloc[:3], num[:3], den[:3])


def test_smoke_and_figure_numeric_reproduction(tmp_path):
    cs = {k: config(k) for k in ("monte_carlo", "calibration")}
    smoke(tmp_path, cs)
    assert json.loads((tmp_path / "smoke.json").read_text())["status"] == "certified feasibility"
    analytical(tmp_path, cs["monte_carlo"])
    a = pd.read_csv(tmp_path / "figure03.csv")
    analytical(tmp_path, cs["monte_carlo"])
    pd.testing.assert_frame_equal(a, pd.read_csv(tmp_path / "figure03.csv"))


def test_evaluation_lock_checks_content_and_consumption(tmp_path, monkeypatch):
    from pathlib import Path

    from data_engineering.sources import digest

    monkeypatch.chdir(tmp_path)
    p = Path("data/partitions")
    p.mkdir(parents=True)
    asset = Path("policy.json")
    asset.write_text('{"status":"statistical indeterminacy","thresholds":null}')
    model = Path("model")
    model.write_bytes(b"frozen")
    # No model is loaded for an empty conservative feasible set.
    data = json.loads(asset.read_text())
    data["model_digest"] = digest(model)
    asset.write_text(json.dumps(data))
    lock = {
        "model": str(model),
        "policy": str(asset),
        "files": {str(model): digest(model), str(asset): digest(asset)},
    }
    (p / "external_freeze.json").write_text(json.dumps(lock))
    model.write_bytes(b"altered")
    with pytest.raises(ValueError, match="changed"):
        external(tmp_path, {})
    assert not (p / "external_access.json").exists()
    model.write_bytes(b"frozen")
    external(tmp_path, {})
    with pytest.raises(FileExistsError):
        external(tmp_path, {})
