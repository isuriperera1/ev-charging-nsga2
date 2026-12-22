"""E1: bound scorer tests. The max-flow answer is checked against an independent linear program and against the simulator."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np, torch
from scipy.optimize import linprog
from src import bound
from src.simulator import prepare, simulate


def one_hour(Lvec, cap, A, x=None, sigma=1.0):
    L = np.zeros((1, 24, len(cap))); L[0, 0] = Lvec
    return bound.bound_unmet(L, cap, np.zeros(len(cap)) if x is None else x, A, sigma, scale=1000)[0]


def test_two_zone_hand_cases():
    A = np.array([[0, 1], [1, 0]])
    cap = np.array([10.0, 10.0])
    assert abs(one_hour([15, 4], cap, A) - 0.0) < 1e-6          # 5 over, 6 spare: all moves
    assert abs(one_hour([20, 4], cap, A) - 4.0) < 1e-6          # 10 over, 6 spare: 4 left
    assert abs(one_hour([20, 4], cap, A, sigma=0.8) - 4.0) < 1e-6   # willing 8, spare 6: 2 + 2 lost = 4
    assert abs(one_hour([20, 4], cap, A, sigma=0.5) - 5.0) < 1e-6   # willing 5 all moves, 5 lost
    assert abs(one_hour([8, 4], cap, A) - 0.0) < 1e-6           # no overflow


def test_isolated_zone_keeps_all_its_overflow():
    A = np.zeros((2, 2)); cap = np.array([10.0, 10.0])
    assert abs(one_hour([17, 0], cap, A) - 7.0) < 1e-6


def test_matches_an_independent_linear_program():
    r = np.random.default_rng(0)
    for _ in range(25):
        Z = 7
        A = (r.random((Z, Z)) < 0.4).astype(float); A = np.triu(A, 1); A = A + A.T
        cap = r.integers(3, 12, Z).astype(float); sigma = float(r.choice([0.5, 0.8, 1.0]))
        Lv = r.random(Z) * cap * 1.8
        got = one_hour(Lv, cap, A, sigma=sigma)
        O = np.maximum(Lv - cap, 0); R = np.maximum(cap - Lv, 0)
        edges = [(i, j) for i in range(Z) for j in range(Z) if A[i, j] and O[i] > 0 and R[j] > 0]
        if edges:
            c = -np.ones(len(edges))
            Aub, bub = [], []
            for i in range(Z):
                Aub.append([1.0 if e[0] == i else 0.0 for e in edges]); bub.append(sigma * O[i])
                Aub.append([1.0 if e[1] == i else 0.0 for e in edges]); bub.append(R[i])
            flow = -linprog(c, A_ub=Aub, b_ub=bub, bounds=(0, None), method="highs").fun
        else:
            flow = 0.0
        assert abs(got - (O.sum() - flow)) < 1e-2, (got, O.sum() - flow)


def _instance(seed, Z=30, S=6):
    r = np.random.default_rng(seed)
    cap = r.integers(4, 25, Z).astype(float)
    A = (r.random((Z, Z)) < 0.15).astype(float); A = np.triu(A, 1); A = A + A.T
    L = r.random((S, 24, Z)) * cap * 2.0
    return L, cap, A, r


def test_bound_is_never_above_the_simulator():
    gaps = []
    for seed in range(6):
        L, cap, A, r = _instance(seed)
        x = np.floor(r.random(len(cap)) * 4)
        Lt, ct, At = prepare(L, cap, A, "cpu", torch.float64)
        sim = simulate(torch.as_tensor(x), Lt, ct, At, sigma=0.8, rounds=3).numpy()
        b = bound.bound_unmet(L, cap, x, A, 0.8, scale=1000)
        assert (b <= sim + 1e-2).all(), (b, sim)
        gaps.append((sim - b).mean())
    assert max(gaps) > 0                                         # the 3-round heuristic is strictly worse somewhere


def test_more_ports_never_raise_the_bound_and_loss_floor_holds():
    L, cap, A, r = _instance(3)
    x1 = np.floor(r.random(len(cap)) * 3); x2 = x1 + np.floor(r.random(len(cap)) * 3)
    b1, b2 = bound.bound_unmet(L, cap, x1, A, 0.8, 1000), bound.bound_unmet(L, cap, x2, A, 0.8, 1000)
    assert (b2 <= b1 + 1e-2).all()
    over = np.maximum(L - (cap + x1), 0).sum((1, 2))
    assert (b1 >= 0.2 * over - 1e-2).all()                       # the (1 - sigma) share can never be recovered


def test_objectives_shape_and_cvar():
    import types
    cfg = types.SimpleNamespace(SPILL_SHARE=0.8, CVAR_ALPHA=0.5)
    L, cap, A, _ = _instance(1, S=4)
    m, c = bound.bound_objectives(L, cap, np.zeros(len(cap)), A, cfg)
    u = bound.bound_unmet(L, cap, np.zeros(len(cap)), A, 0.8)
    assert abs(m - u.mean()) < 1e-9 and abs(c - np.sort(u)[-2:].mean()) < 1e-9 and c >= m
