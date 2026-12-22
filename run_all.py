"""One command runs the whole pipeline end to end: data -> ML demand model -> scenarios -> optimisers -> held-out scoring ->
bound check -> chosen layout, table, plots -> adaptive December update (E10).

  python run_all.py                    QUICK demo on CPU (small settings, a few minutes)        <- default
  python run_all.py --full             the real settings, ONE seed (hours on CPU; about 5 min on a GPU: add --device cuda)
  python run_all.py --test             run the test-suite first, then the pipeline

The 30-seed study (E4) is a separate script: e4_run.py + e4_analyse.py (about 45 min on two GPUs).
Data: clone https://github.com/IntelligentSystemsLab/UrbanEV into this folder (so UrbanEV/data/occupancy.csv exists),
or set CW_DATA to the folder that holds occupancy.csv. Results are written to results/run_all_<mode>/.
Everything is seeded; GPU sums can differ from CPU sums at about 1e-5."""
import sys, time, argparse, pathlib, subprocess
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
p = argparse.ArgumentParser()
p.add_argument("--full", action="store_true"); p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
p.add_argument("--test", action="store_true")
a = p.parse_args()
import numpy as np, pandas as pd, torch
import config as cfg
if not (cfg.DATA_DIR / "occupancy.csv").exists():
    sys.exit(f"Data not found at {cfg.DATA_DIR}\nRun:  git clone --depth 1 https://github.com/IntelligentSystemsLab/UrbanEV.git UrbanEV\n"
             f"or set the environment variable CW_DATA to the folder that contains occupancy.csv")
if a.test:
    subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/"], check=False)
from src import data, ml, scenarios as sc, optimise as op, bound, decision
from src.world import World

dev = "cuda" if a.device == "cuda" and torch.cuda.is_available() else "cpu"
Q = not a.full
S_opt, S_fin, pop, gens = (20, 40, 30, 20) if Q else (cfg.S_OPT, cfg.S_FINAL, cfg.POP_SIZE, cfg.N_GEN)
g_kw = dict(chunk=20, ncand=20) if Q else dict(chunk=10, ncand=40)
if Q:
    cfg.ML_SCALES = (0.3,)          # quick demo: use the sigma the full run selected instead of searching for it
out = pathlib.Path(cfg.OUT_DIR) / ("run_all_quick" if Q else "run_all_full"); out.mkdir(parents=True, exist_ok=True)
times = {}
def step(name, t0):
    times[name] = time.time() - t0
print(f"mode: {'QUICK' if Q else 'FULL'}, device {dev}; S_opt {S_opt}, S_final {S_fin}, population {pop}, generations {gens}; output {out}")

# 1 ---------------------------------------------------------------- data
t = time.time(); d = data.load(cfg)
print("\n[1] DATA"); [print(f"  {k}: {v}") for k, v in data.summary(d).items()]
print("  cleaning:", d["clean_report"]); step("1 data", t)

# 2 ---------------------------------------------------------------- ML
t = time.time(); W = World(cfg, dev, dev)
c = ml._cells(d); sp = ml.split_rows(d); fit, val = sp["train"] & c["valid"], sp["cal"] & c["valid"]
X, _ = ml.make_features(d, c["u"], fit); capr = d["cap"][c["zi"]]
nv = ml.fit_naive(X, c["u"], fit, cfg, val, dev)
preds = {"seasonal": ml.seasonal_u(d, c["u"], fit), "naive XGBoost": ml.predict_u(nv, X, cfg, False), "AFT XGBoost": W.pu}
print(f"\n[2] ML: held-out Jan-Feb error in piles per zone-hour (AFT sigma {W.sigma})")
for k, v in preds.items():
    sc_ = ml.score(v, c["u"], c["cens"], c["valid"], capr, sp["test"]); print(f"  {k:14s} MAE {sc_['MAE']:.3f}  RMSE {sc_['RMSE']:.3f}  bias {sc_['bias']:+.3f}")
step("2 ML", t)

# 3 ---------------------------------------------------------------- scenarios
t = time.time(); inst = W.instance(S_opt, 0); fin = W.instance(S_fin, 1000, held_out=True)
chk = W.instance(S_fin, 5, held_out=True, growth={1.0: 1.0})
obs = d["L"][W.test].sum((1, 2)).mean(); gen = chk.Lt.cpu().numpy().sum((1, 2)).mean()
print(f"\n[3] SCENARIOS: at growth 1.0 the generator gives {100*gen/obs:.0f}% of the observed held-out daily load; "
      f"no-new-ports unmet: optimisation set {inst.f0[0]:.1f}, final set {fin.f0[0]:.1f} port-h/day; budget {inst.B} ports")
step("3 scenarios", t)

# 4 ---------------------------------------------------------------- optimisers
t = time.time(); _, path = op.greedy_path(inst, levels=10, **g_kw); marks = sorted(path)
G = torch.stack([path[m] for m in marks]); step("4a greedy", t)
t = time.time(); Fs, Xs, _ = op.nsga2(inst, 0, pop=pop, gens=gens, seeds=list(G)); step("4b NSGA-II seeded", t)
t = time.time(); Fu, Xu, _ = op.nsga2(inst, 0, pop=pop, gens=gens); step("4c NSGA-II unseeded", t)
t = time.time(); _, Xr = op.random_search(inst, pop * gens, 0); step("4d random search", t)
prop = op.proportional(inst)[None]; none = torch.zeros(1, inst.Z, dtype=torch.float64)
ev = lambda i, X_: i.evaluate(X_.to(torch.float64).to(dev))
print("\n[4] OPTIMISERS: scored on fresh held-out scenarios (HV = hypervolume, higher is better)")
print(f"  {'method':22s} {'layouts':>7s} {'HV':>7s} {'best unmet':>11s} {'ports':>6s}")
for name, L_ in (("no new ports", none), ("proportional split", prop), ("greedy path", G), ("NSGA-II unseeded", Xu),
                 ("NSGA-II + greedy seeds", Xs), ("random search", Xr)):
    F_ = ev(fin, L_); k = int(np.argmin(F_[:, 0]))
    print(f"  {name:22s} {len(L_):7d} {op.hypervolume(F_, fin):7.4f} {F_[k,0]:11.1f} {int(L_[k].sum()):6d}")

# 5 ---------------------------------------------------------------- bound check
t = time.time(); Ln = fin.Lt.double().cpu().numpy(); An = fin.At.double().cpu().numpy()
print("\n[5] BOUND: simulator vs perfect redistribution (max-flow), mean unmet port-h/day")
for name, x in (("no new ports", none[0]), ("proportional split", prop[0]), ("greedy, 50% budget", G[len(G)//2 - 1]), ("greedy, 100% budget", G[-1])):
    bm, _ = bound.bound_objectives(Ln, fin.piles, x.numpy(), An, cfg)
    print(f"  {name:20s} simulator {float(ev(fin, x[None])[0,0]):7.1f}   bound {bm:7.1f}")
step("5 bound check", t)

# 6 ---------------------------------------------------------------- decision output
t = time.time(); import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
Ff, Fg = ev(fin, Xs), ev(fin, G); k = decision.knee(Fs); x = Xs[k].numpy()
fig, ax = plt.subplots(figsize=(7.5, 4.8))
ax.scatter(Xs.sum(1).numpy(), Ff[:, 0], c=(Xs > 0).sum(1).numpy(), cmap="viridis", s=26, label="NSGA-II front (seeded)")
ax.plot(G.sum(1).numpy(), Fg[:, 0], "r.-", label="greedy path"); ax.scatter([0], [fin.f0[0]], c="k", marker="s", label="no new ports")
ax.scatter([Xs[k].sum()], [Ff[k, 0]], facecolors="none", edgecolors="red", s=170, label="chosen (knee)")
ax.set_xlabel("ports added"); ax.set_ylabel("mean unmet, port-hours/day (held-out)"); ax.set_yscale("symlog", linthresh=10)
ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(out / "front.png", dpi=130)
peak = np.quantile((inst.Lt.cpu().numpy() / d["cap"][None, None, :]).reshape(-1, inst.Z), 0.95, axis=0)
tbl = pd.DataFrame({"zone": d["zones"], "piles": d["cap"].astype(int), "added": x.astype(int), "new_total": (d["cap"] + x).astype(int),
                    "p95_demand_over_piles": peak.round(2)}).sort_values("added", ascending=False)
tbl.to_csv(out / "chosen_layout.csv", index=False)
inf = pd.read_csv(cfg.DATA_DIR / "inf.csv").groupby("TAZID")[["longitude", "latitude"]].mean().reindex(d["zones"])
fig, ax = plt.subplots(figsize=(7, 6)); ax.scatter(inf.longitude, inf.latitude, s=6, c="lightgrey")
m_ = x > 0; ax.scatter(inf.longitude[m_], inf.latitude[m_], s=x[m_] * 3, c="crimson", alpha=0.6)
ax.set_xlabel("longitude"); ax.set_ylabel("latitude"); ax.set_title("ports added (area = amount)"); fig.tight_layout(); fig.savefig(out / "map.png", dpi=130)
print(f"\n[6] DECISION: chosen layout (knee of the front) = {int(x.sum())} ports in {int((x>0).sum())} zones; held-out unmet "
      f"{Ff[k,0]:.1f} vs {fin.f0[0]:.1f} with no new ports; CVaR {Ff[k,1]:.1f}; cost {Ff[k,2]:.0f}")
print(tbl.head(8).to_string(index=False)); step("6 decision output", t)

# 7 ---------------------------------------------------------------- adaptive step (E10)
t = time.time(); print("\n[7] ADAPTIVE STEP (E10): refit on December, regenerate scenarios, re-plan from a cold start; both plans scored on the same Jan-Feb cases")
subprocess.run([sys.executable, "e10_run.py", "--device", dev, "--out", str(out)] + ([] if a.full else ["--quick"]),
               cwd=str(pathlib.Path(__file__).resolve().parent), check=False); step("7 adaptive step (E10)", t)

print("\nRUNTIME (seconds)"); [print(f"  {k:22s} {v:7.1f}") for k, v in times.items()]
print(f"  {'total':22s} {sum(times.values()):7.1f}\nfiles in {out}: front.png, map.png, chosen_layout.csv, and e10_* from the adaptive step")
