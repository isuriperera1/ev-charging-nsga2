"""E1: scenario generator tests (synthetic arrays, instant)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from src import scenarios as sc


def tiny(D=10, Z=6, seed=0):
    r = np.random.default_rng(seed)
    cap = r.integers(4, 20, Z).astype(float)
    return dict(L=np.zeros((D, 24, Z)), cap=cap, split=np.array(["train"] * 6 + ["cal"] * 4)), r


def test_zero_residual_and_growth_one_returns_the_prediction():
    d, r = tiny()
    P = r.random((10 * 24 * 6,)) * 0.8
    L, info = sc.generate(d, P, np.zeros_like(P), 5, 0, np.arange(6), np.arange(6, 10), {1.0: 1.0}, 0.1)
    expect = P.reshape(10, 24, 6)[info["cond"]] * d["cap"][None, None, :]
    assert np.allclose(L, expect)


def test_growth_scales_load_and_probabilities_are_used():
    d, r = tiny()
    P = r.random((10 * 24 * 6,)) * 0.8
    L, info = sc.generate(d, P, np.zeros_like(P), 400, 0, np.arange(6), np.arange(6, 10), {1.0: 0.25, 2.0: 0.75}, 0.1)
    base = P.reshape(10, 24, 6)[info["cond"]] * d["cap"][None, None, :]
    assert np.allclose(L, base * info["growth"][:, None, None])
    assert abs((info["growth"] == 2.0).mean() - 0.75) < 0.08


def test_residual_days_are_kept_whole_and_only_from_given_days():
    d, r = tiny()
    P = np.full(10 * 24 * 6, 0.5)
    res = r.normal(0, 0.3, P.shape)
    L, info = sc.generate(d, P, res, 30, 1, np.arange(6), np.arange(6, 10), {1.0: 1.0}, 0.1)
    assert set(info["res"]) <= set(range(6, 10)) and set(info["cond"]) <= set(range(6))
    R = res.reshape(10, 24, 6)
    expect = np.clip((0.5 + 0.1) * np.exp(R[info["res"]]) - 0.1, 0, None) * d["cap"][None, None, :]
    assert np.allclose(L, expect)                                   # the whole 24 x Z residual pattern of one day is used


def test_residuals_invert_and_ignore_invalid_cells():
    u = np.array([0.0, 0.5, 1.0]); pred = np.array([0.2, 0.5, 0.8]); valid = np.array([True, True, False])
    r = sc.log_residuals(pred, u, valid, 0.1)
    assert r[1] == 0 and r[2] == 0 and r[0] < 0
    assert np.allclose(np.clip((pred + 0.1) * np.exp(r) - 0.1, 0, None)[:2], u[:2])


def test_reproducible_and_never_negative():
    d, r = tiny()
    P = r.random((10 * 24 * 6,)); res = r.normal(0, 1.0, P.shape)
    a = sc.generate(d, P, res, 20, 7, np.arange(6), np.arange(6, 10), {1.0: 1.0}, 0.1)[0]
    b = sc.generate(d, P, res, 20, 7, np.arange(6), np.arange(6, 10), {1.0: 1.0}, 0.1)[0]
    assert np.array_equal(a, b) and (a >= 0).all()
