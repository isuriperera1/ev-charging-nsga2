"""Bound-scorer run (CPU only): time it, measure the gap to the simulator, check that both rank layouts the same way.
Layouts: no new ports, proportional, greedy path (10 budget levels), a short seeded NSGA-II front, random layouts."""
import sys, time, pathlib, argparse
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np, torch
from scipy.stats import spearmanr
import config as cfg
from src import optimise as op, bound
from src.world import World

p = argparse.ArgumentParser(); p.add_argument("--S", type=int, default=100); p.add_argument("--S_small", type=int, default=20)
p.add_argument("--n_random", type=int, default=20); p.add_argument("--threads", type=int, default=1)
a = p.parse_args()
torch.set_num_threads(a.threads)                       # keep the CPU free for anything running in the background
T0 = time.time()
W = World(cfg, "cpu", "cpu")
small = W.instance(a.S_small, 0)
fin = W.instance(a.S, 1000, held_out=True)
print(f"set-up {time.time()-T0:.0f}s; scoring {a.S} held-out-condition scenarios per layout")

t = time.time(); xg, path = op.greedy_path(small); print(f"greedy on {a.S_small} scenarios: {time.time()-t:.0f}s")
seeds = [path[m] for m in sorted(path)]
t = time.time(); F, Xn, _ = op.nsga2(small, 0, pop=30, gens=30, seeds=seeds); print(f"short NSGA-II: {time.time()-t:.0f}s, {len(Xn)} layouts")
_, Xr = op.random_search(small, 2000, 1)
rng = np.random.default_rng(0)
Xr = Xr[rng.choice(len(Xr), min(a.n_random, len(Xr)), replace=False)]

sets = {"none": torch.zeros(1, fin.Z, dtype=torch.float64), "proportional": op.proportional(small)[None],
        "greedy path": torch.stack(seeds).double(), "NSGA-II (short)": Xn[:: max(1, len(Xn) // 10)].double(), "random": Xr.double()}
L, cap, A = fin.Lt.double().numpy(), fin.piles, fin.At.double().numpy()
rows = []
for name, X in sets.items():
    for k in range(len(X)):
        x = X[k].numpy()
        t = time.time(); bm, bc = bound.bound_objectives(L, cap, x, A, cfg); tb = time.time() - t
        sm, sc = fin.evaluate(X[k:k + 1])[0, :2]
        rows.append((name, float(sm), float(bm), float(sc), float(bc), tb))
tb_all = np.array([r[5] for r in rows])
print(f"\nbound time per layout ({a.S} scenarios x 24 h): median {np.median(tb_all):.1f}s, max {tb_all.max():.1f}s "
      f"-> for 500 scenarios about {np.median(tb_all)*500/a.S:.0f}s")
print(f"\n{'layouts':16s} {'n':>3s} | mean unmet: simulator  bound  simulator/bound | CVaR: simulator  bound  simulator/bound")
for name in sets:
    r = [x for x in rows if x[0] == name]
    sm, bm, sc, bc = (np.mean([x[i] for x in r]) for i in (1, 2, 3, 4))
    print(f"{name:16s} {len(r):3d} | {sm:21.1f} {bm:7.1f} {sm/max(bm,1e-9):13.2f} | {sc:17.1f} {bc:7.1f} {sc/max(bc,1e-9):13.2f}")
sm = np.array([r[1] for r in rows]); bm = np.array([r[2] for r in rows])
sc_ = np.array([r[3] for r in rows]); bc = np.array([r[4] for r in rows])
good = np.array([r[0] in ("greedy path", "NSGA-II (short)") for r in rows])
d_ = bm - sm
print(f"\nbound <= simulator (tolerance 0.01 port-h/day = integer rounding of the capacities): {bool((d_ <= 0.01).all())}; "
      f"largest excess {d_.max():.5f}; mean simulator minus bound {(-d_).mean():.3f}")
print(f"Spearman rank agreement of mean unmet, all {len(rows)} layouts: {spearmanr(sm, bm)[0]:.3f}; "
      f"only greedy + NSGA-II layouts ({int(good.sum())}): {spearmanr(sm[good], bm[good])[0]:.3f}")
print(f"Spearman rank agreement of CVaR, all layouts: {spearmanr(sc_, bc)[0]:.3f}; good layouts only: {spearmanr(sc_[good], bc[good])[0]:.3f}")
print(f"total {time.time()-T0:.0f}s")
