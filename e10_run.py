"""E10: one December update, cold start (the adaptive step; LO2 and LO4).
  Initial plan : model fitted on Sep-Oct (61 days), calibrated on Nov. Scenarios, residuals and greedy seeds use Sep-Nov only.
  Updated plan : model fitted on Sep-Nov (91 days), calibrated on Dec. Scenarios, residuals and greedy seeds use Sep-Dec.
  Each plan: refit the demand model, regenerate scenarios, rebuild the greedy seeds, run NSGA-II from a FRESH population
  (same seeding method, same random seed, same budget). Nothing from the first plan is carried into the second.
  Common test: both plans are locked and scored on the same Jan-Feb 2023 cases (observed days x growth, and AFT scenarios).
Runs in about 3 min on one T4 (152 s measured)."""
import sys, time, pathlib, argparse
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np, pandas as pd, torch
import config as cfg
from src import optimise as op, decision, scenarios as sc, ml
from src.world import World

p = argparse.ArgumentParser(); p.add_argument("--device", default="cuda")
p.add_argument("--S_opt", type=int, default=cfg.S_OPT); p.add_argument("--S_final", type=int, default=cfg.S_FINAL)
p.add_argument("--gens", type=int, default=cfg.N_GEN); p.add_argument("--pop", type=int, default=cfg.POP_SIZE)
p.add_argument("--seed", type=int, default=0); p.add_argument("--levels", type=int, default=20)
p.add_argument("--quick", action="store_true"); p.add_argument("--out", default=None)
p.add_argument("--chunk", type=int, default=10); p.add_argument("--ncand", type=int, default=40)
a = p.parse_args()
if a.quick:                                              # small settings for the CPU demo in run_all.py
    cfg.ML_SCALES = (0.3,); a.S_opt, a.S_final, a.pop, a.gens, a.chunk, a.ncand = 20, 40, 30, 20, 20, 20
dev = "cuda" if torch.cuda.is_available() and a.device == "cuda" else "cpu"
out = pathlib.Path(a.out or cfg.OUT_DIR); out.mkdir(parents=True, exist_ok=True)
T0 = time.time()
ev = lambda inst, X: inst.evaluate(X.to(torch.float64).to(dev))
PLANS = {"initial": ("2022-11-01", "2022-12-01"), "updated": ("2022-12-01", "2023-01-01")}   # (TRAIN_END, CAL_END)
orig = (cfg.TRAIN_END, cfg.CAL_END)
R = {}
for name, (te, ce) in PLANS.items():
    cfg.TRAIN_END, cfg.CAL_END = te, ce
    t = time.time(); W = World(cfg, dev, "cuda" if dev == "cuda" else "cpu"); d = W.d
    cnt = {k: int((np.asarray(d["split"]) == k).sum()) for k in ("train", "cal", "test")}
    inst = W.instance(a.S_opt, 0)                              # conditions and residuals from the days BEFORE the held-out start
    last = d["dates"][W.pre].max().date()
    print(f"\n[{name}] fit on {cnt['train']} days, calibrate on {cnt['cal']} days, scenarios use days up to {last}; "
          f"AFT sigma {W.sigma}; no-new-ports unmet on its own scenarios {inst.f0[0]:.1f}; setup {time.time()-t:.0f}s", flush=True)
    t = time.time(); _, path = op.greedy_path(inst, levels=a.levels, chunk=a.chunk, ncand=a.ncand); marks = sorted(path)
    G = torch.stack([path[m] for m in marks]); seeds = [path[m] for m in marks][1::2]
    print(f"[{name}] greedy path {time.time()-t:.0f}s", flush=True)
    t = time.time(); F, X, _ = op.nsga2(inst, a.seed, pop=a.pop, gens=a.gens, seeds=seeds)      # cold start: fresh population
    print(f"[{name}] NSGA-II (seeded, seed {a.seed}) {time.time()-t:.0f}s, front {len(X)}", flush=True)
    R[name] = dict(W=W, inst=inst, F=F, X=X, G=G)
cfg.TRAIN_END, cfg.CAL_END = orig

# ------------------------------------------------------------------ common test: Jan-Feb 2023, locked plans
W2 = R["updated"]["W"]; d = W2.d; test = W2.test
assert len(test) == 59 and str(d["dates"][test].min().date()) == "2023-01-01", "held-out days are not Jan-Feb 2023"
S = a.S_final
sets = {"observed days x growth": op.Instance(cfg, d["cap"], d["A"], sc.model_free(d, S, 2000, test, cfg.GROWTH_CASES), dev),
        "AFT scenarios (updated model)": W2.instance(S, 1000, held_out=True)}
B = R["initial"]["inst"].B; Z = R["initial"]["inst"].Z
layouts = {"no new ports": torch.zeros(1, Z, dtype=torch.float64)}
for name in PLANS:
    r = R[name]; k = decision.knee(r["F"]); r["knee"] = k
    layouts[f"{name}: knee"] = r["X"][k][None]
    for lim in (0.5, 1.0):
        j = decision.pick_by_spend(r["F"][:, 0], r["X"].sum(1).numpy(), [B * lim])[0]
        if j is not None: layouts[f"{name}: {int(lim*100)}% budget"] = r["X"][j][None]
print(f"\nCommon test: the same {len(test)} Jan-Feb days, S = {S} per set. Layouts were picked on each plan's own optimisation scenarios.")
for sn, fin in sets.items():
    print(f"\n  {sn}: mean unmet / CVaR (port-h/day) and cost")
    print(f"  {'layout':22s} {'ports':>6s} {'zones':>5s} {'unmet':>8s} {'CVaR':>8s} {'cost':>7s}")
    for ln, X1 in layouts.items():
        f = ev(fin, X1)[0]
        print(f"  {ln:22s} {int(X1.sum()):6d} {int((X1 > 0).sum()):5d} {f[0]:8.1f} {f[1]:8.1f} {f[2]:7.0f}")
    print(f"  hypervolume of the whole front: initial {op.hypervolume(ev(fin, R['initial']['X']), fin):.4f}, "
          f"updated {op.hypervolume(ev(fin, R['updated']['X']), fin):.4f}")

# ------------------------------------------------------------------ what the update changed
x1 = layouts["initial: knee"][0].numpy(); x2 = layouts["updated: knee"][0].numpy()
z1, z2 = x1 > 0, x2 > 0
print(f"\nChosen (knee) layouts: initial {int(x1.sum())} ports in {int(z1.sum())} zones; updated {int(x2.sum())} ports in {int(z2.sum())} zones")
print(f"  zones in both {int((z1 & z2).sum())}, only in initial {int((z1 & ~z2).sum())}, only in updated {int((~z1 & z2).sum())}; "
      f"Jaccard overlap {(z1 & z2).sum() / max((z1 | z2).sum(), 1):.2f}; ports that differ (L1/2) {np.abs(x2 - x1).sum() / 2:.0f}")
c2 = ml._cells(d); sp2 = ml.split_rows(d); capr = d["cap"][c2["zi"]]
print("Jan-Feb forecast error of each demand model (MAE, piles per zone-hour, valid cells):  " + ", ".join(
    f"{n} {ml.score(R[n]['W'].pu, c2['u'], c2['cens'], c2['valid'], capr, sp2['test'])['MAE']:.3f}" for n in PLANS))
tbl = pd.DataFrame({"zone": d["zones"], "piles": d["cap"].astype(int), "initial_added": x1.astype(int),
                    "updated_added": x2.astype(int), "change": (x2 - x1).astype(int)})
tbl = tbl.reindex(tbl["change"].abs().sort_values(ascending=False).index)
tbl.to_csv(out / "e10_changes.csv", index=False)
print("\nLargest changes by zone:"); print(tbl.head(10).to_string(index=False))
np.savez(out / "e10_layouts.npz", initial_knee=x1, updated_knee=x2, F_initial=R["initial"]["F"], F_updated=R["updated"]["F"],
         X_initial=R["initial"]["X"].numpy(), X_updated=R["updated"]["X"].numpy())
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    inf = pd.read_csv(cfg.DATA_DIR / "inf.csv").groupby("TAZID")[["longitude", "latitude"]].mean().reindex(d["zones"])
    fig, ax = plt.subplots(figsize=(7, 6)); ax.scatter(inf.longitude, inf.latitude, s=6, c="lightgrey", label="all zones")
    dx = x2 - x1
    for m_, col, lab in ((dx > 0, "crimson", "more ports after the update"), (dx < 0, "royalblue", "fewer ports after the update")):
        ax.scatter(inf.longitude[m_], inf.latitude[m_], s=np.abs(dx[m_]) * 4, c=col, alpha=0.65, label=f"{lab} ({int(m_.sum())} zones)")
    ax.set_xlabel("longitude"); ax.set_ylabel("latitude"); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(out / "e10_changes_map.png", dpi=150)
    print("map saved")
except Exception as e:
    print("map skipped:", e)
print(f"\nsaved e10_changes.csv, e10_layouts.npz, e10_changes_map.png in {out}; total {time.time()-T0:.0f}s")
