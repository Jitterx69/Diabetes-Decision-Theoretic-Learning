import numpy as np
import pandas as pd
import pytest

from calibration.monotone import fit
from data_engineering.partitions import assign
from data_engineering.sources import recode
from ddtl.analytical import prevalence
from ddtl.io import config
from ddtl.simulation import trials
from statistical_inference.metrics import delong, holm, mcnemar, primary


def test_harmonized_response():
    rule = config("cohort_harmonization")["dictionary"]["combined"]
    np.testing.assert_equal(
        recode(pd.Series([1, 2, 3, 4, 7, 9, np.nan]), rule).to_numpy(), [1, 0, 0, 1, np.nan, np.nan, np.nan]
    )


def test_grouping_and_holdout():
    c = config("cohort_harmonization")
    c.update(features=["bmi"], duplicate_policy="grouped")
    d = pd.DataFrame(
        {
            "year": [2015] * 200,
            "group": [0] * 200,
            "source_row": np.arange(200),
            "bmi": np.tile(np.arange(20), 10),
            "combined": np.arange(200) % 2,
        }
    )
    a = assign(d, c)
    assert len(a) == len(d) and a.groupby("bmi").partition.nunique().max() == 1
    d.loc[0, "year"] = 2023
    with pytest.raises(ValueError):
        assign(d, c)


def test_monotone_calibration():
    s = np.linspace(0.01, 0.99, 32)
    y = (s < 0.5).astype(int)
    for family in ("sigmoid", "isotonic"):
        p = fit(s, y, family, 0.001).predict(s)
        assert (np.diff(p) >= -1e-12).all()


def test_paired_statistics():
    y = np.array([0, 0, 0, 1, 1, 1])
    a = np.array([0.1, 0.2, 0.3, 0.6, 0.7, 0.8])
    assert delong(y, a, a) == (0.0, 0.0, 1.0)
    assert mcnemar(y, a > 0.5, a > 0.5) == (0, 0, 1.0)
    np.testing.assert_allclose(holm([0.02, 0.001, 0.9]), [0.04, 0.003, 0.9])
    d = primary(y, [0] * 6, a > 0.5, a > 0.5, [0], config("statistical_analysis"))
    assert d["D_Se"] == d["D_Sp"] == 0 and not d["meets_endpoint"]


def test_prevalence_identity_and_repeatability():
    ppv, f1 = prevalence(np.array([0.2]), 0.8, 0.9)
    assert ppv[0] == pytest.approx(0.16 / 0.24) and f1[0] == pytest.approx(0.32 / 0.44)
    cfg = config("monte_carlo")
    cfg["scenarios"] = ["principal"]
    a = pd.DataFrame(trials(cfg, "smoke"))
    b = pd.DataFrame(trials(cfg, "smoke"))
    pd.testing.assert_frame_equal(a, b)


def test_float32_endpoint_scores_have_finite_calibration_diagnostics():
    from calibration.diagnostics import summarize

    scores = np.array([0, 0, 0.25, 0.5, 0.75, 1, 1], dtype=np.float32)
    result = summarize([0, 1, 0, 1, 0, 1, 0], scores, 4)
    assert np.isfinite([result["joint_intercept"], result["joint_slope"]]).all()
    assert scores[-1] == 1 and scores[0] == 0
