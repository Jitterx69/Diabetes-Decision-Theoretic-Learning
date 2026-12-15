import numpy as np

from certification.dkw_envelopes import Bands
from decision_optimization.cumulative_lp import recover
from decision_optimization.graph_closure import SINK, SOURCE, Closure, build
from decision_optimization.problem import make_problem


def test_terminal_conflict():
    se = np.array([[[0.9], [0.1]]])
    sp = np.ones_like(se)
    p = make_problem([0.5], Bands(se, se, sp, sp), 0, 0, 0.1, 0.1, 0.5)
    assert build(p, 1) is None


def test_level_cut_with_fractional_tie():
    c = Closure(
        [np.array([0, 2]), np.array([1, 3])],
        {((0, 1), (1, 1)), ((1, 1), (0, 1))},
        {(0, 1): 0.5, (1, 1): -0.5},
    )
    assert recover(c, {SOURCE: 1, SINK: 0, (0, 1): 0.4, (1, 1): 0.4}, 0) in [(0, 1), (2, 3)]
