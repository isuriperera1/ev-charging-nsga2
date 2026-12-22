"""E9: does the demand model change where the ports go?  AFT model vs seasonal baseline, five matched seeds.
Matched: same seed -> same day draws, growth draws and residual-day draws for both models; same greedy seeding, population, generations.
Plans are picked at matched port allowances (25, 50, 75, 100% of the budget) on each model's OWN optimisation scenarios.
Both are scored on the SAME neutral cases: held-out Jan-Feb observed days x growth (no forecasting model judges its own output).
Also reports zone overlap (Jaccard) between the two models, and between seeds of the same model (the search-noise baseline).
Runs in about 12 min on one T4 (711 s measured)."""
import sys, time, pathlib, argparse, itertools
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np, pandas as pd, torch
import config as cfg
from src import optimise as op, decision, scenarios as sc, ml
from src.world import World

p = argparse.ArgumentParser(); p.add_argument("--device", default="cuda"); p.add_argument("--seeds", type=int, default=5)
p.add_argument("--S_opt", type=int, default=cfg.S_OPT); p.add_argument("--S_final", type=int, default=cfg.S_FINAL)
p.add_argument("--gens", type=int, default=cfg.N_GEN); p.add_argument("--pop", type=int, default=cfg.POP_SIZE)
p.add_argument("--levels", type=int, default=20)
a = p.parse_args()
dev = "cuda" if torch.cuda.is_available() and a.device == "cuda" else "cpu"
out = pathlib.Path(cfg.OUT_DIR); out.mkdir(parents=True, exist_ok=True)
T0 = time.time()
ev = lambda inst, X: inst.evaluate(X.to(torch.float64).to(dev))
W = World(cfg, dev, "cuda" if dev == "cuda" else "cpu"); d = W.d
c = ml._cells(d); sp = ml.split_rows(d); fit = sp["train"] & c["valid"]
pu = {"AFT": W.pu, "seasonal": ml.seasonal_u(d, c["u"], fit)}
res = {k: sc.log_residuals(v, c["u"], c["valid"], cfg.ML_SHIFT) for k, v in pu.items()}
neutral = op.Instance(cfg, d["cap"], d["A"], sc.model_free(d, a.S_final, 3000, W.test, cfg.GROWTH_CASES), dev)
B, Z = neutral.B, neutral.Z
limits = (0.25, 0.5, 0.75, 1.0)
print(f"neutral test set: {len(W.test)} held-out days x growth, S = {a.S_final}; no-new-ports unmet {neutral.f0[0]:.1f}, CVaR {neutral.f0[1]:.1f}; budget {B} ports", flush=True)

R = {}
for s in range(a.seeds):
    for m in pu:
        t = time.time()
        L, _ = sc.generate(d, pu[m], res[m], a.S_opt, s, W.pre, W.pre, cfg.GROWTH_CASES, cfg.ML_SHIFT)
        inst = op.Instance(cfg, d["cap"], d["A"], L, dev)
        _, path = op.greedy_path(inst, levels=a.levels); marks = sorted(path)
        seeds_ = [path[k] for k in marks][1::2]
        F, X, _ = op.nsga2(inst, s, pop=a.pop, gens=a.gens, seeds=seeds_)
        picks = decision.pick_by_spend(F[:, 0], X.sum(1).numpy(), [B * l for l in limits])
        R[(m, s)] = dict(picks=picks, X=X, hv=op.hypervolume(ev(neutral, X), neutral))
        print(f"seed {s} {m:8s} done in {time.time()-t:.0f}s (front {len(X)}, no-new-ports on its own scenarios {inst.f0[0]:.1f})", flush=True)

rows, Zs = [], {}
for (m, s), r in R.items():
    for li, j in enumerate(r["picks"]):
        if j is None: continue
        x = r["X"][j]; f = ev(neutral, x[None])[0]
        rows.append(dict(model=m, seed=s, allowance=limits[li], ports=int(x.sum()), zones=int((x > 0).sum()),
                         unmet=f[0], cvar=f[1], cost=f[2]))
        Zs[(m, s, li)] = (x.numpy() > 0)
df = pd.DataFrame(rows); df.to_csv(out / "e9_rows.csv", index=False)
jac = lambda u, v: float((u & v).sum() / max((u | v).sum(), 1))
ms = lambda v: f"{np.mean(v):7.1f} ({np.std(v):4.1f})"
print(f"\nScored on the neutral Jan-Feb cases. Mean (sd) over {a.seeds} seeds; paired difference = AFT minus seasonal, same seed.")
for li, l in enumerate(limits):
    q = df[df.allowance == l]
    A_, S_ = q[q.model == "AFT"].sort_values("seed"), q[q.model == "seasonal"].sort_values("seed")
    if len(A_) != a.seeds or len(S_) != a.seeds:
        print(f"\nallowance {int(l*100)}%: layouts missing for some seeds, skipped"); continue
    print(f"\nallowance {int(l*100)}% of the budget")
    for k, lab in (("unmet", "mean unmet"), ("cvar", "CVaR"), ("cost", "cost"), ("ports", "ports"), ("zones", "zones")):
        dd = A_[k].values - S_[k].values
        print(f"  {lab:11s} AFT {ms(A_[k])}  seasonal {ms(S_[k])}  | paired diff {ms(dd)}  AFT lower in {int((dd < 0).sum())} of {a.seeds}")
    cross = [jac(Zs[("AFT", s, li)], Zs[("seasonal", s, li)]) for s in range(a.seeds)]
    wa = [jac(Zs[("AFT", i, li)], Zs[("AFT", j, li)]) for i, j in itertools.combinations(range(a.seeds), 2)]
    ws = [jac(Zs[("seasonal", i, li)], Zs[("seasonal", j, li)]) for i, j in itertools.combinations(range(a.seeds), 2)]
    print(f"  zone overlap (Jaccard): AFT vs seasonal, same seed {np.mean(cross):.2f};  between seeds of AFT {np.mean(wa):.2f};  between seeds of seasonal {np.mean(ws):.2f}")
hA = np.array([R[("AFT", s)]["hv"] for s in range(a.seeds)]); hS = np.array([R[("seasonal", s)]["hv"] for s in range(a.seeds)])
print(f"\nHypervolume of the whole front on the neutral cases: AFT {hA.mean():.4f} ({hA.std():.4f}), seasonal {hS.mean():.4f} ({hS.std():.4f}), "
      f"paired diff {np.mean(hA - hS):+.4f}, AFT higher in {int((hA > hS).sum())} of {a.seeds}")
print(f"\nsaved e9_rows.csv in {out}; total {time.time()-T0:.0f}s")
