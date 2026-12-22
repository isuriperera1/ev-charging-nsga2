"""E5 + E7 + decision output, one run (about 6-8 min on a T4; run it AFTER E4 has finished).
  E5  greedy path vs the NSGA-II front, unmet load against ports used (plot)
  E7  held-out Jan-Feb: layouts chosen over spend levels, scored on AFT scenarios and on model-free scenarios
      (real days x growth), with and without the Spring Festival week; simulator for everything, max-flow bound on two sets
  8   the chosen layout (knee of the front): per-zone table and map
Layouts are picked on the OPTIMISATION scenarios only; the held-out scenarios are used for scoring."""
import sys, time, argparse, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np, pandas as pd, torch
import config as cfg
from src import optimise as op, bound, decision, scenarios as sc
from src.world import World

p = argparse.ArgumentParser()
p.add_argument("--device", default="cuda"); p.add_argument("--S_opt", type=int, default=cfg.S_OPT)
p.add_argument("--S_final", type=int, default=cfg.S_FINAL); p.add_argument("--gens", type=int, default=cfg.N_GEN)
p.add_argument("--pop", type=int, default=cfg.POP_SIZE); p.add_argument("--no_bound", action="store_true")
a = p.parse_args()
dev = "cuda" if torch.cuda.is_available() and a.device == "cuda" else "cpu"
out = pathlib.Path(cfg.OUT_DIR); out.mkdir(parents=True, exist_ok=True)
T0 = time.time()
ev = lambda inst, X: inst.evaluate(X.to(torch.float64).to(dev))

W = World(cfg, dev, "cuda" if dev == "cuda" else "cpu"); d = W.d
inst = W.instance(a.S_opt, 0)
B = inst.B
t = time.time(); _, path = op.greedy_path(inst, levels=20); marks = sorted(path)
G20 = torch.stack([path[m] for m in marks]); seeds = [path[m] for m in marks][1::2]     # 10%, 20%, ... 100% as in E4
print(f"greedy path {time.time()-t:.0f}s")
t = time.time(); F, X, _ = op.nsga2(inst, 0, pop=a.pop, gens=a.gens, seeds=seeds); print(f"NSGA-II (seeded, seed 0) {time.time()-t:.0f}s, front {len(X)}")
prop = op.proportional(inst)[None]

# ------------------------------------------------------------------ held-out scenario sets
a_, b_ = cfg.HOLIDAYS[-1]                                    # Spring Festival week (2023 dates verified, see config)
dates, test = d["dates"], W.test
sf = test[(dates[test] >= a_) & (dates[test] <= b_)]
nosf = np.setdiff1d(test, sf)
print(f"held-out days {len(test)}: Spring Festival week {len(sf)} days ({a_} to {b_}, State Council dates), other {len(nosf)}")
def free(S, seed, days):
    return op.Instance(cfg, d["cap"], d["A"], sc.model_free(d, S, seed, days, cfg.GROWTH_CASES), dev)
S = a.S_final
sets = {"AFT all": W.instance(S, 1000, cond_days=test), "AFT no-SF": W.instance(S, 1001, cond_days=nosf),
        "AFT SF-only": W.instance(S, 1002, cond_days=sf), "free all": free(S, 2000, test),
        "free no-SF": free(S, 2001, nosf), "free SF-only": free(S, 2002, sf)}

# ------------------------------------------------------------------ layouts at spend levels (picked on the optimisation scenarios)
levels = (0.25, 0.5, 0.75, 1.0)
Fg = ev(inst, G20); ports_g = G20.sum(1).numpy()
pick_g = decision.pick_by_spend(Fg[:, 0], ports_g, [B * l for l in levels])
pick_n = decision.pick_by_spend(F[:, 0], X.sum(1).numpy(), [B * l for l in levels])
rows = [("no new ports", "-", torch.zeros(1, inst.Z, dtype=torch.float64)), ("proportional", "100%", prop)]
for l, i, j in zip(levels, pick_g, pick_n):
    if i is not None: rows.append(("greedy", f"{int(l*100)}%", G20[i][None]))
    if j is not None: rows.append(("NSGA-II", f"{int(l*100)}%", X[j][None]))

print(f"\nE7: mean unmet port-h/day on held-out scenario sets (lower is better). B = {B} ports")
names = list(sets)
print(f"{'layout':14s} {'spend':>5s} {'ports':>6s} {'zones':>5s} | " + " ".join(f"{n:>12s}" for n in names))
table = []
for m, lvl, X1 in rows:
    vals = [float(ev(sets[n], X1)[0, 0]) for n in names]
    table.append((m, lvl, int(X1.sum()), int((X1 > 0).sum()), vals))
    print(f"{m:14s} {lvl:>5s} {int(X1.sum()):6d} {int((X1>0).sum()):5d} | " + " ".join(f"{v:12.1f}" for v in vals))
base = table[0][4]
print("\nreduction vs no new ports (%):")
for m, lvl, pt, zn, vals in table[1:]:
    print(f"{m:14s} {lvl:>5s} | " + " ".join(f"{100*(1-v/max(b,1e-9)):11.0f}%" for v, b in zip(vals, base)))

if not a.no_bound:
    print("\nBound (perfect redistribution) vs simulator, mean unmet, two sets:")
    for n in ("AFT all", "free all"):
        inst_n = sets[n]; Ln = inst_n.Lt.double().cpu().numpy(); An = inst_n.At.double().cpu().numpy()
        res = []
        for m, lvl, X1 in rows:
            bm, _ = bound.bound_objectives(Ln, inst_n.piles, X1[0].numpy(), An, cfg)
            res.append((m, lvl, float(ev(inst_n, X1)[0, 0]), bm))
        print(f"  {n}: " + "; ".join(f"{m} {lvl}: sim {s:.1f} / bound {b:.1f}" for m, lvl, s, b in res))

# ------------------------------------------------------------------ E5 plot
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
fin = sets["AFT all"]
Ff = ev(fin, X); Fgf = ev(fin, G20)
k = decision.knee(F)                                          # chosen on the optimisation scenarios
fig, ax = plt.subplots(figsize=(7.5, 4.8))
sc_ = ax.scatter(X.sum(1).numpy(), Ff[:, 0], c=(X > 0).sum(1).numpy(), cmap="viridis", s=26, label="NSGA-II front (seeded)")
plt.colorbar(sc_, label="zones expanded")
ax.plot(G20.sum(1).numpy(), Fgf[:, 0], "r.-", label="greedy path (5% steps)")
ax.scatter([0], [fin.f0[0]], c="k", marker="s", label="no new ports")
ax.scatter([prop.sum()], [float(ev(fin, prop)[0, 0])], c="orange", marker="^", s=60, label="proportional split")
ax.scatter([X[k].sum()], [Ff[k, 0]], facecolors="none", edgecolors="red", s=170, label="chosen (knee)")
ax.set_xlabel("ports added"); ax.set_ylabel("mean unmet load, port-hours/day (held-out conditions)")
ax.set_yscale("symlog", linthresh=10); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(out / "e5_front.png", dpi=150)
hv = lambda FF: op.hypervolume(FF, fin)
print(f"\nE5: HV on the final scenarios: greedy layouts alone {hv(ev(fin, torch.stack(seeds))):.4f}, NSGA-II front {hv(Ff):.4f}")

# ------------------------------------------------------------------ decision output
x = X[k].numpy()
zones = d["zones"]; piles = d["cap"]
peak = np.quantile((inst.Lt.cpu().numpy() / piles[None, None, :]).reshape(-1, inst.Z), 0.95, axis=0)
tbl = pd.DataFrame({"zone": zones, "piles": piles.astype(int), "added": x.astype(int), "new_total": (piles + x).astype(int),
                    "p95_demand_over_piles": peak.round(2)})
tbl.sort_values("added", ascending=False).to_csv(out / "chosen_layout.csv", index=False)
print(f"\nChosen layout (knee of the front): {int(x.sum())} ports in {int((x>0).sum())} zones; "
      f"unmet {Ff[k,0]:.1f} (no new ports {fin.f0[0]:.1f}), CVaR {Ff[k,1]:.1f}, cost {Ff[k,2]:.0f}")
print(tbl.sort_values("added", ascending=False).head(12).to_string(index=False))
inf = pd.read_csv(cfg.DATA_DIR / "inf.csv").groupby("TAZID")[["longitude", "latitude"]].mean().reindex(zones)
fig, ax = plt.subplots(figsize=(7, 6))
ax.scatter(inf.longitude, inf.latitude, s=6, c="lightgrey", label="all zones")
m_ = x > 0
ax.scatter(inf.longitude[m_], inf.latitude[m_], s=x[m_] * 3, c="crimson", alpha=0.6, label="ports added (area = amount)")
ax.set_xlabel("longitude"); ax.set_ylabel("latitude"); ax.legend(); fig.tight_layout(); fig.savefig(out / "chosen_map.png", dpi=150)
np.savez(out / "final_layouts.npz", greedy=G20.numpy(), front=X.numpy(), F_opt=F, F_final=Ff, chosen=x, marks=np.array(marks))
print(f"\nsaved: e5_front.png, chosen_map.png, chosen_layout.csv, final_layouts.npz in {out}; total {time.time()-T0:.0f}s")
