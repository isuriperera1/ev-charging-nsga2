"""E8: change one assumption at a time, layouts held fixed (no re-optimisation).
Layouts: no new ports, proportional split, greedy at the same number of ports as the chosen layout, and the chosen layout
(the knee of the seeded NSGA-II front, seed 0; loaded from results/e10_layouts.npz when it exists, otherwise recomputed).
Scored on two Jan-Feb sets: observed days x growth ("observed") and AFT scenarios ("AFT").
  1) growth multiplier 1.10, 1.30, 1.75 (one case at a time)   2) spill-over share sigma 0.6, 0.8, 1.0   3) zone charge F 0, 15, 30 (cost only)
Runs in under 1 min on one T4 (20 s measured)."""
import sys, time, pathlib, argparse
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np, torch
import config as cfg
from src import optimise as op, decision, scenarios as sc
from src.world import World

p = argparse.ArgumentParser(); p.add_argument("--device", default="cuda")
p.add_argument("--S_opt", type=int, default=cfg.S_OPT); p.add_argument("--S_final", type=int, default=cfg.S_FINAL)
a = p.parse_args()
dev = "cuda" if torch.cuda.is_available() and a.device == "cuda" else "cpu"
out = pathlib.Path(cfg.OUT_DIR); out.mkdir(parents=True, exist_ok=True)
T0 = time.time()
ev = lambda inst, X: inst.evaluate(X.to(torch.float64).to(dev))
W = World(cfg, dev, "cuda" if dev == "cuda" else "cpu"); d = W.d; test = W.test
inst = W.instance(a.S_opt, 0)
Z = inst.Z
f = out / "e10_layouts.npz"
if f.exists():
    x = torch.as_tensor(np.load(f)["updated_knee"], dtype=torch.float64); print("chosen layout loaded from", f)
else:
    _, path = op.greedy_path(inst, levels=20); marks = sorted(path); sd = [path[m] for m in marks][1::2]
    F, X, _ = op.nsga2(inst, 0, pop=cfg.POP_SIZE, gens=cfg.N_GEN, seeds=sd); x = X[decision.knee(F)]; print("chosen layout recomputed (seed 0)")
nports = int(x.sum())
_, path = op.greedy_path(inst, levels=20); G = torch.stack([path[m] for m in sorted(path)])
j = decision.pick_by_spend(ev(inst, G)[:, 0], G.sum(1).numpy(), [nports])[0]
layouts = {"no new ports": torch.zeros(Z, dtype=torch.float64), "proportional": op.proportional(inst),
           "greedy (same ports)": G[j], "chosen (knee)": x}
print(f"chosen layout: {nports} ports in {int((x > 0).sum())} zones; greedy comparison uses {int(layouts['greedy (same ports)'].sum())} ports in {int((layouts['greedy (same ports)'] > 0).sum())} zones")
S = a.S_final
free = lambda seed, g: op.Instance(cfg, d["cap"], d["A"], sc.model_free(d, S, seed, test, g), dev)

def table(title, sets):
    print(f"\n{title}")
    for sn, inst_s in sets.items():
        base = float(ev(inst_s, layouts["no new ports"][None])[0, 0]); cells = []
        for ln, x_ in layouts.items():
            fo = ev(inst_s, x_[None])[0]
            cells.append(f"{ln}: {fo[0]:6.1f} / {fo[1]:7.1f}" + ("" if ln == "no new ports" else f" ({100*(1-fo[0]/max(base,1e-9)):3.0f}%)"))
        print(f"  {sn:9s} " + " | ".join(cells))
print("Each cell: mean unmet / CVaR in port-h/day, then % reduction in mean unmet versus no new ports.")
# 1 growth, one case at a time
for g in sorted(cfg.GROWTH_CASES):
    table(f"1) growth x{g} only (sigma {cfg.SPILL_SHARE})", {"observed": free(5000 + int(100 * g), {g: 1.0}), "AFT": W.instance(S, 1000, held_out=True, growth={g: 1.0})})
# 2 sigma, mixed growth
mixed = {"observed": free(2000, cfg.GROWTH_CASES), "AFT": W.instance(S, 1000, held_out=True)}
sig0 = cfg.SPILL_SHARE
for s in (0.6, 0.8, 1.0):
    cfg.SPILL_SHARE = s
    table(f"2) spill-over share sigma = {s} (mixed growth)", mixed)
cfg.SPILL_SHARE = sig0
# 3 zone charge F: cost only
print("\n3) zone charge F: cost = ports + F x zones (layouts fixed)")
print(f"  {'layout':22s} {'ports':>6s} {'zones':>5s} " + " ".join(f"{'F=' + str(F_):>8s}" for F_ in (0, 15, 30)))
for ln, x_ in layouts.items():
    pt, zn = int(x_.sum()), int((x_ > 0).sum())
    print(f"  {ln:22s} {pt:6d} {zn:5d} " + " ".join(f"{pt + F_ * zn:8.0f}" for F_ in (0, 15, 30)))
print(f"\ntotal {time.time()-T0:.0f}s")
