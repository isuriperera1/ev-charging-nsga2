import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from src import stats


def test_a12_extremes_symmetry_and_ties():
    assert stats.a12([5, 6, 7], [1, 2, 3]) == 1.0
    assert stats.a12([1, 2, 3], [5, 6, 7]) == 0.0
    assert stats.a12([1, 2, 3], [1, 2, 3]) == 0.5
    x, y = np.random.default_rng(0).normal(size=20), np.random.default_rng(1).normal(0.5, 1, 20)
    assert abs(stats.a12(x, y) + stats.a12(y, x) - 1) < 1e-12


def test_mwu_separated_vs_same_and_constants():
    p, a = stats.mwu(np.arange(20) + 100.0, np.arange(20) * 1.0)
    assert p < 1e-6 and a == 1.0
    r = np.random.default_rng(0)
    p2, a2 = stats.mwu(r.normal(size=30), r.normal(size=30))
    assert p2 > 0.05 and 0.3 < a2 < 0.7
    assert stats.mwu([1.0, 1.0], [1.0, 1.0])[0] == 1.0


def test_holm_known_example_and_monotone():
    adj = stats.holm([0.01, 0.04, 0.03, 0.005])             # sorted: .005 .01 .03 .04 -> x4 x3 x2 x1 -> .02 .03 .06 .06
    assert np.allclose(adj, [0.03, 0.06, 0.06, 0.02])
    assert (stats.holm([0.5, 0.6]) <= 1).all()


def test_magnitude_labels():
    assert stats.magnitude(0.5) == "negligible" and stats.magnitude(1.0) == "large" and stats.magnitude(0.0) == "large"
