"""Pipeline slice: data -> demand model (AFT) -> scenarios -> greedy / NSGA-II / baselines -> held-out re-scoring.

Optimisation scenarios : conditions from Sep-Dec days, residuals from Sep-Dec days (seed s).
Final scenarios        : conditions from the HELD-OUT Jan-Feb days, residuals from Sep-Dec, different seed.
All layouts are re-scored on the final scenarios; the table is on those numbers.
"""
import sys, time, pathlib, argparse
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np, torch
import config as cfg
from src import data, ml, scenarios as sc, optimise as op

p = argparse.ArgumentParser()
p.add_argument("--device", default="cuda"); p.add_argument("--S_opt", type=int, default=cfg.S_OPT)
p.add_argument("--S_final", type=int, default=cfg.S_FINAL); p.add_argument("--gens", type=int, default=cfg.N_GEN)
p.add_argument("--pop", type=int, default=cfg.POP_SIZE); p.add_argument("--skip_growth_table", action="store_true")
a = p.parse_args()
dev = "cuda" if torch.cuda.is_available() and a.device == "cuda" else "cpu"
T0 = time.time()

d = data.load(cfg); c = ml._cells(d); sp = ml.split_rows(d)
fit, val = sp["train"] & c["valid"], sp["cal"] & c["valid"]
X, _ = ml.make_features(d, c["u"], fit)
aft, sg = ml.fit_aft(X, c["u"], c["cens"], fit, cfg, val, a.device)
pu = ml.predict_u(aft, X, cfg)
res = sc.log_residuals(pu, c["u"], c["valid"], cfg.ML_SHIFT)
pre, test = sc.days_of(d, "train", "cal"), sc.days_of(d, "test")
print(f"demand model ready ({time.time()-T0:.0f}s), AFT sigma {sg}; growth cases {cfg.GROWTH_CASES}")


def inst_for(S, seed, cond, growth):
    L, _ = sc.generate(d, pu, res, S, seed, cond, pre, growth, cfg.ML_SHIFT)
    return op.Instance(cfg, d["cap"], d["A"], L, dev)


# ---------------------------------------------------------------- what does each growth case ask for? (greedy only)
if not a.skip_growth_table:
    print("\nGrowth case by case (greedy, optimisation scenarios): how much does expansion help, and how many ports does greedy use?")
    for g in sorted(cfg.GROWTH_CASES):
        i = inst_for(a.S_opt, 0, pre, {g: 1.0})
        x, path = op.greedy_path(i)
        f = i.evaluate(x.to(dev).to(torch.float64)[None])[0]
        print(f"x{g}: no new ports unmet {i.f0[0]:7.1f} -> greedy {f[0]:7.1f} port-h/day "
              f"({100*(1-f[0]/i.f0[0]):.0f}% less) using {int(x.sum())} of {i.B} ports in {int((x>0).sum())} zones")

# ---------------------------------------------------------------- the main comparison on the mixed growth cases
inst = inst_for(a.S_opt, 0, pre, cfg.GROWTH_CASES)
fin = inst_for(a.S_final, 1000, test, cfg.GROWTH_CASES)
print(f"\nMixed growth. Optimisation scenarios: no new ports unmet {inst.f0[0]:.1f}, CVaR {inst.f0[1]:.1f}; "
      f"final (held-out conditions, {a.S_final} scenarios): unmet {fin.f0[0]:.1f}, CVaR {fin.f0[1]:.1f}")
R = {}
t = time.time(); xg, path = op.greedy_path(inst); print(f"greedy {time.time()-t:.0f}s")
R["greedy"] = torch.stack([path[m] for m in sorted(path)])
R["proportional"] = op.proportional(inst)[None]
seeds = [path[m] for m in sorted(path)]
for name, sd in (("NSGA-II unseeded", None), ("NSGA-II + greedy seeds", seeds)):
    t = time.time(); F, Xl, log = op.nsga2(inst, 0, pop=a.pop, gens=a.gens, seeds=sd)
    R[name] = Xl; print(f"{name} {time.time()-t:.0f}s")
t = time.time(); _, Xr = op.random_search(inst, a.pop * a.gens, 0); R["random search"] = Xr; print(f"random search {time.time()-t:.0f}s")

print(f"\nRe-scored on the FINAL scenarios (held-out conditions). HV uses the final instance's scaling.")
print(f"{'method':24s} {'layouts':>7s} {'HV':>7s} | best-unmet layout: {'unmet':>7s} {'CVaR':>7s} {'cost':>6s} {'ports':>6s} {'zones':>6s}")
Ff0 = fin.f0
print(f"{'no new ports':24s} {1:7d} {op.hypervolume(Ff0[None], fin):7.4f} | {'':19s} {Ff0[0]:7.1f} {Ff0[1]:7.1f} {0:6.0f} {0:6d} {0:6d}")
for name, Xl in R.items():
    Xl = Xl.to(torch.float64)
    Ff = fin.evaluate(Xl.to(dev))
    k = int(np.argmin(Ff[:, 0]))
    print(f"{name:24s} {len(Xl):7d} {op.hypervolume(Ff, fin):7.4f} | {'':19s} {Ff[k,0]:7.1f} {Ff[k,1]:7.1f} {Ff[k,2]:6.0f} "
          f"{int(Xl[k].sum()):6d} {int((Xl[k]>0).sum()):6d}")
print(f"\ntotal {time.time()-T0:.0f}s")
