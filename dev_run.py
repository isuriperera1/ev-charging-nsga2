"""Development run: real data -> dev scenarios -> greedy path -> NSGA-II (seeded vs unseeded) -> HV + timing.
Not a reported result: scenarios are real days x one growth factor (see src/scenarios.py)."""
import sys, time, argparse, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np, torch
import config as cfg
from src import data, scenarios, optimise as op

p = argparse.ArgumentParser()
p.add_argument("--S", type=int, default=100)
p.add_argument("--growth", type=float, default=1.75)
p.add_argument("--gens", type=int, default=200)
p.add_argument("--pop", type=int, default=100)
a = p.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", dev)

t = time.time(); d = data.load(cfg); print(f"data loaded {time.time()-t:.1f}s")
L = scenarios.dev_load(d, a.S, a.growth, seed=0)
inst = op.Instance(cfg, d["cap"], d["A"], L, dev)
print(f"B={inst.B} ports, Z={inst.Z}, S={a.S}, growth x{a.growth}")
print(f"no new ports: mean unmet {inst.f0[0]:.1f} port-h/day, CVaR {inst.f0[1]:.1f}")

t = time.time(); xg, path = op.greedy_path(inst); tg = time.time() - t
Fg = inst.evaluate(torch.stack([path[m] for m in sorted(path)]).to(dev).to(torch.float64))
print(f"greedy {tg:.1f}s: unmet by budget level {[round(float(f), 1) for f in Fg[:, 0]]}")
xp = op.proportional(inst); Fp = inst.evaluate(xp[None].to(dev))
print(f"proportional: unmet {Fp[0,0]:.1f}, CVaR {Fp[0,1]:.1f}, cost {Fp[0,2]:.0f}")

seeds = [path[m] for m in sorted(path)]
res = {}
for name, sd in [("unseeded", None), ("greedy-seeded", seeds)]:
    t = time.time(); F, X, log = op.nsga2(inst, 0, pop=a.pop, gens=a.gens, seeds=sd)
    res[name] = (F, X, log)
    print(f"NSGA-II {name}: {time.time()-t:.1f}s, front {len(F)} layouts, HV {op.hypervolume(F, inst):.4f}, "
          f"best unmet {F[:,0].min():.1f}, HV at 10 samples {[round(h,3) for _, h in log[::max(1,len(log)//5)]]}")

t = time.time(); Fr, Xr = op.random_search(inst, a.pop * a.gens, 0)
print(f"random search {time.time()-t:.1f}s, HV {op.hypervolume(Fr, inst):.4f}")
print(f"greedy alone HV {op.hypervolume(Fg, inst):.4f}, proportional HV {op.hypervolume(Fp, inst):.4f}")
