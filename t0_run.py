"""T0: why is the no-new-ports shortage ~305 on Sep-Dec conditions but 221.6 on Jan-Feb? No optimiser, no layouts.
Prints the no-new-ports unmet load (port-h/day) for each growth case and the mix, by which days supply the conditions."""
import sys, time, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np, torch
import config as cfg
from src.world import World

t0 = time.time()
dev = "cuda" if torch.cuda.is_available() else "cpu"
W = World(cfg, dev, dev); d = W.d
a_, b_ = cfg.HOLIDAYS[-1]                                   # Spring Festival week (dates verified, see config)
dates, test = d["dates"], W.test
sf = test[(dates[test] >= a_) & (dates[test] <= b_)]
nosf = np.setdiff1d(test, sf)
sets = {"Sep-Dec": W.pre, "Jan-Feb all": test, "Jan-Feb no-SF": nosf, "Jan-Feb SF-only": sf}
S, SEED = 500, 7
gs = sorted(cfg.GROWTH_CASES)
print(f"World ready in {time.time()-t0:.0f}s. Condition days: " + ", ".join(f"{k} {len(v)}" for k, v in sets.items()))
print("\nObserved mean daily load (pile-hours, capped at the piles), by condition days:")
for k, v in sets.items():
    print(f"  {k:16s} {d['L'][v].sum((1, 2)).mean():8.0f}")
print(f"\nNo-new-ports unmet load, port-h/day (S = {S}, same seed for every set):")
print(f"{'conditions from':16s} " + " ".join(f"x{g:<6}" for g in gs) + "  weighted mix   mixed-growth set")
for k, v in sets.items():
    per = [float(W.instance(S, SEED, cond_days=v, growth={g: 1.0}).f0[0]) for g in gs]
    wmix = sum(cfg.GROWTH_CASES[g] * x for g, x in zip(gs, per))
    mixed = float(W.instance(S, SEED, cond_days=v).f0[0])
    print(f"{k:16s} " + " ".join(f"{x:7.1f}" for x in per) + f"  {wmix:12.1f}  {mixed:14.1f}")
print(f"\nFor reference, earlier runs: Sep-Dec mix 305 (scen_run), 342.9 (S=100 optimisation set), Jan-Feb all 221.6 (final set). total {time.time()-t0:.0f}s")
