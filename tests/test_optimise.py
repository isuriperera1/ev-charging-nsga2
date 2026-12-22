"""E1: optimiser tests on a tiny synthetic instance (seconds, no dataset)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np, torch
import config as cfg
from src import optimise as op

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def tiny(seed=0, Z=40, S=12):
    r = np.random.default_rng(seed)
    piles = r.integers(4, 30, Z).astype(float)
    A = (r.random((Z, Z)) < 0.15).astype(float); A = np.triu(A, 1); A = A + A.T
    L = r.random((S, 24, Z)) * piles * 2.2                       # stressed network, so extra ports matter
    return op.Instance(cfg, piles, A, L, DEV)


def test_hypervolume_of_origin_is_ref_cubed():
    inst = tiny()
    zero = np.zeros((1, 3))
    assert abs(op.hypervolume(zero, inst, ref=1.1) - 1.1 ** 3) < 1e-9


def test_greedy_path_is_monotone_and_feasible():
    inst = tiny()
    x, path = op.greedy_path(inst, chunk=3, ncand=15, levels=5)
    assert x.sum() <= inst.B and (x <= inst.dec.cap.cpu()).all()
    F = [inst.evaluate(path[m].to(inst.dev)[None].to(torch.float64))[0, 0] for m in sorted(path)]
    assert all(F[i + 1] <= F[i] + 1e-6 for i in range(len(F) - 1))      # more budget never hurts
    assert F[-1] < inst.f0[0]


def test_proportional_is_feasible():
    inst = tiny()
    x = op.proportional(inst)
    assert x.sum() <= inst.B and (x <= inst.dec.cap.cpu()).all()


def test_random_search_returns_feasible_nondominated():
    inst = tiny()
    F, X = op.random_search(inst, 300, seed=1)
    assert len(F) == len(op.nondominated(F)) and (X.sum(1) <= inst.B).all()


def test_nsga2_returns_feasible_consistent_front_and_seeding_helps():
    inst = tiny()
    xg, path = op.greedy_path(inst, chunk=3, ncand=15, levels=5)
    seeds = [path[m] for m in sorted(path)]
    F, X, log = op.nsga2(inst, seed=0, pop=30, gens=15, seeds=seeds, log_every=5)
    assert (X.sum(1) <= inst.B).all() and (X <= inst.dec.cap.cpu()).all()
    F2 = inst.evaluate(X.to(inst.dev).to(torch.float64))
    assert np.allclose(F, F2, rtol=1e-4, atol=1e-3)                       # reported F = re-scored layouts
    assert len(op.nondominated(F)) == len(F)
    Fseed = inst.evaluate(torch.stack(seeds).to(inst.dev).to(torch.float64))
    assert op.hypervolume(F, inst) >= op.hypervolume(Fseed, inst) - 1e-6   # elitism: never worse than the seeds
    hv = [h for _, h in log]
    assert all(hv[i + 1] >= hv[i] - 1e-9 for i in range(len(hv) - 1))      # HV never decreases over generations


def test_nsga2_reproducible_for_a_seed():
    inst = tiny()
    a = op.nsga2(inst, seed=3, pop=20, gens=6)[0]
    b = op.nsga2(inst, seed=3, pop=20, gens=6)[0]
    assert np.allclose(np.sort(a, 0), np.sort(b, 0), rtol=1e-5, atol=1e-4)
