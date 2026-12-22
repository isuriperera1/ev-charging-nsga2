"""E3: limited comparison of population size at equal evaluation budgets (20,000 evaluations each).
50 x 400, 100 x 200, 200 x 100 generations; seeded with the greedy layouts (10 seeds, the same for every setting);
development (optimisation) scenarios only; crossover and mutation settings fixed. Not a tuning study: three seeds, one scenario set.
Runs in about 9 min on one T4 (515 s measured)."""
import sys, time, pathlib, argparse
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np, torch
import config as cfg
from src import optimise as op
from src.world import World

p = argparse.ArgumentParser(); p.add_argument("--device", default="cuda"); p.add_argument("--seeds", type=int, default=3)
p.add_argument("--S_opt", type=int, default=cfg.S_OPT); p.add_argument("--budget", type=int, default=20000)
a = p.parse_args()
dev = "cuda" if torch.cuda.is_available() and a.device == "cuda" else "cpu"
T0 = time.time()
W = World(cfg, dev, "cuda" if dev == "cuda" else "cpu"); inst = W.instance(a.S_opt, 0)
_, path = op.greedy_path(inst, levels=20); sd = [path[m] for m in sorted(path)][1::2]
print(f"{len(sd)} greedy seed layouts; evaluation budget {a.budget}; {a.seeds} seeds; optimisation scenarios S = {a.S_opt}", flush=True)
rows = {}
for pop in (50, 100, 200):
    gens = a.budget // pop
    for s in range(a.seeds):
        t = time.time(); F, X, _ = op.nsga2(inst, s, pop=pop, gens=gens, seeds=sd)
        rows.setdefault(pop, []).append((op.hypervolume(F, inst), len(X), time.time() - t))
        print(f"pop {pop:3d} x {gens:3d} gens, seed {s}: HV {rows[pop][-1][0]:.4f}, front {len(X)}, {rows[pop][-1][2]:.0f}s", flush=True)
print("\nHypervolume on the optimisation scenarios (higher is better), mean (sd) over seeds")
for pop, r in rows.items():
    h = np.array([x[0] for x in r]); print(f"  population {pop:3d} x {a.budget // pop:3d} generations: HV {h.mean():.4f} ({h.std():.4f}), front size {np.mean([x[1] for x in r]):.0f}, {np.mean([x[2] for x in r]):.0f}s per run; greedy seeds are {100*len(sd)/pop:.0f}% of the population")
print(f"\ntotal {time.time()-T0:.0f}s")
