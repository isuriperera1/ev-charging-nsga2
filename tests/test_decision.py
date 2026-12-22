import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from src import decision, scenarios as sc


def test_pick_by_spend_respects_the_limit_and_picks_lowest_unmet():
    unmet = [100, 60, 40, 30, 30, 10]
    ports = [0, 100, 200, 300, 250, 500]
    assert decision.pick_by_spend(unmet, ports, [0, 150, 260, 600]) == [0, 1, 4, 5]     # tie at 30: fewer ports (250)
    assert decision.pick_by_spend([5], [10], [5]) == [None]


def test_knee_is_the_balanced_point():
    F = np.array([[0.0, 10.0], [1.0, 1.0], [10.0, 0.0], [6.0, 6.0]])
    assert decision.knee(F) == 1
    assert decision.knee(np.array([[3.0, 3.0]])) == 0


def test_model_free_scenarios():
    L = np.arange(5 * 24 * 3, dtype=float).reshape(5, 24, 3)
    d = dict(L=L)
    out = sc.model_free(d, 200, 0, np.array([1, 3]), {1.0: 0.5, 2.0: 0.5})
    assert out.shape == (200, 24, 3)
    ratios = {(round(out[i, 5, 0] / L[1, 5, 0], 6)) for i in range(200)} | {(round(out[i, 5, 0] / L[3, 5, 0], 6)) for i in range(200)}
    assert 1.0 in ratios or 2.0 in ratios
    assert all(any(np.allclose(out[i], L[k] * g) for k in (1, 3) for g in (1.0, 2.0)) for i in range(40))
    assert np.array_equal(out, sc.model_free(d, 200, 0, np.array([1, 3]), {1.0: 0.5, 2.0: 0.5}))
