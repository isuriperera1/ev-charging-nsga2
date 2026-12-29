# ===== TEST 3: a fresh run with a NEW random seed, one dashboard (no GIFs) — about 6-7 min on GPU =====
# What changes from the last dashboard: new search scenarios and a new NSGA-II seed (SEED), and the middle growth case.
# What stays: your real plan (737 ports, 34 zones) for the map panels, and the headline tiles from 19 Dec.
SEED   = 1        # new random seed (the last dashboard used 0)
GROWTH = 1.3      # demand multiplier for the one-day replay: 1.1, 1.3 or 1.75
import os, sys, time, warnings, numpy as np, pandas as pd, torch, matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.lines import Line2D
from IPython.display import display
warnings.filterwarnings("ignore", "All-NaN")
T0 = time.time()
os.environ["CW_ROOT"] = "/kaggle/working/demo"; ROOT = os.environ["CW_ROOT"]
sys.path.insert(0, ROOT); os.chdir(ROOT)
import config as cfg
cfg.ML_SCALES = (0.3,)
from src import data, simulator, optimise as op
from src.world import World
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.optimize import minimize
from pymoo.core.callback import Callback
dev = "cuda" if torch.cuda.is_available() else "cpu"
POP, GENS, S, CH, NC = (100, 200, 100, 10, 40) if dev == "cuda" else (40, 60, 20, 20, 20)
TAG = "full settings (population 100 × 200, 100 scenarios)" if dev == "cuda" else "demo settings (no GPU: population 40 × 60, 20 scenarios)"
print("device:", dev, "·", TAG)

# ---- 1) the simulator on one busy held-out day, with your real plan
d = data.load(cfg); zones, cap = d["zones"], d["cap"]
res = cfg.OUT_DIR
run = next((res / p for p in ("run_all_full", "run_all_quick") if (res / p / "chosen_layout.csv").exists()), None)
assert run is not None, "no chosen_layout.csv: run  python run_all.py --full --device cuda  first (Step 2)"
plan = pd.read_csv(run / "chosen_layout.csv").set_index("zone")["added"].reindex(zones).fillna(0).values.astype(float)
xy = pd.read_csv(cfg.DATA_DIR / "inf.csv").groupby("TAZID")[["longitude", "latitude"]].mean().reindex(zones).values
_A, _cap = torch.tensor(d["A"], dtype=torch.float64), torch.tensor(cap, dtype=torch.float64)
test = np.flatnonzero(np.asarray(d["split"]) == "test")
L = d["L"][test].astype(float)
ok = d["valid"].reshape(d["L"].shape)[test]                       # stuck readings -> that zone-hour's median
L = np.where(ok, L, np.nan_to_num(np.nanmedian(np.where(ok, L, np.nan), axis=0))[None]) * GROWTH
X = np.stack([np.zeros_like(plan), plan])
U = simulator.simulate(torch.tensor(X), torch.tensor(L), _cap, _A, cfg.SPILL_SHARE, cfg.SPILL_ROUNDS).numpy()
k = int(np.argmax(U[0])); day = pd.Timestamp(d["dates"][test[k]]).strftime("%a %d %b %Y")
_, det = simulator.simulate(torch.tensor(X), torch.tensor(L[k:k + 1]), _cap, _A, cfg.SPILL_SHARE, cfg.SPILL_ROUNDS, detail=True)
served, left, absorbed = (det[n][:, 0].numpy() for n in ("served", "left", "absorbed_in"))
util = served / (cap + X)[:, None, :]; hour_unmet = left.sum(-1)
print(f"plan {int(plan.sum())} ports in {int((plan>0).sum())} zones ({run.name}); day {day} x{GROWTH}: "
      f"unmet {hour_unmet[0].sum():.0f} -> {hour_unmet[1].sum():.0f} ({100*(1-hour_unmet[1].sum()/max(hour_unmet[0].sum(),1e-9)):.0f}% less)")
print(f"all {len(test)} Jan-Feb days at x{GROWTH}: mean unmet {U[0].mean():.1f} -> {U[1].mean():.1f} port-h/day "
      f"({100*(1-U[1].mean()/max(U[0].mean(),1e-9)):.0f}% less)")

# ---- 2) NSGA-II with the new seed, seeded vs unseeded
W = World(cfg, dev, dev)
inst = W.instance(S, SEED)                                       # new search scenarios (seed SEED)
_, path = op.greedy_path(inst, levels=10, chunk=CH, ncand=NC)
G = torch.stack([path[m] for m in sorted(path)]).to(torch.float64)
Fg = inst.evaluate(G.to(inst.dev)); hv_g = op.hypervolume(Fg, inst); f0 = float(inst.f0[0])
class Snap(Callback):
    def __init__(s): super().__init__(); s.F, s.hv, s.ev = [], [], []
    def notify(s, a):
        s.F.append(a.pop.get("F").copy()); s.hv.append(op.hypervolume(a.opt.get("F"), inst)); s.ev.append(a.evaluator.n_eval)
def run_ga(seeded):
    init = np.random.default_rng(SEED).random((POP, inst.dec.n_var))
    if seeded: init[:len(G)] = inst.dec.encode(G.to(inst.dev)).cpu().numpy()
    cb = Snap()
    minimize(op._Prob(inst), NSGA2(pop_size=POP, sampling=init, crossover=SBX(prob=0.9, eta=15), mutation=PM(eta=20),
             eliminate_duplicates=True), ("n_gen", GENS), seed=SEED, verbose=False, callback=cb)
    return cb
cbS, cbU = run_ga(True), run_ga(False)
print(f"hypervolume (search scenarios, seed {SEED}): seeded {cbS.hv[-1]:.3f}, unseeded {cbU.hv[-1]:.3f}, greedy alone {hv_g:.3f}   "
      f"[seed 0 today: 0.951 / 0.760 / 0.919]")

# ---- 3) the dashboard
INK, GREY, GREEN, BLUE, RED, ORANGE = "#1a202c", "#4a5568", "#2f855a", "#2b6cb0", "#c53030", "#c05621"
plt.rcParams.update({"font.size": 11, "axes.titlesize": 13, "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False})
fig = plt.figure(figsize=(20, 12.5), facecolor="white")
fig.text(0.02, 0.965, "EV charging capacity expansion in Shenzhen: censored-demand ML + NSGA-II", fontsize=22, weight="bold", color=INK)
fig.text(0.02, 0.937, "275 zones · 17,532 piles · budget up to +10% ports (1,753) · three goals: low unmet charging, low worst-case (CVaR), low cost",
         fontsize=13, color=GREY)

# ---- row 1: headline numbers (full GPU run, 19 Dec 2026)
kpis = [("Recommended plan", "737 ports", "in 34 zones (knee of the Pareto front)", GREEN),
        ("Unmet charging", "−59%", "real Jan–Feb days: 219.5 → 90.2 port-h/day", GREEN),
        ("Cost", "1,247", "port-equivalents = ports + 15 × zones", ORANGE),
        ("Search quality (hypervolume)", "0.954", "NSGA-II seeded vs greedy 0.92, unseeded 0.81", BLUE),
        ("Simulator check", "≈1%", "gap to max-flow bound, 42 layouts", GREY)]
w, gap, x0, y0, h = 0.182, 0.012, 0.02, 0.80, 0.115
for i, (lab, big, small, c) in enumerate(kpis):
    x = x0 + i * (w + gap)
    fig.patches.append(FancyBboxPatch((x, y0), w, h, boxstyle="round,pad=0,rounding_size=0.008", transform=fig.transFigure,
                                      facecolor="#f7f8fa", edgecolor="#cbd5e0", lw=1.2))
    fig.patches.append(plt.Rectangle((x, y0), 0.004, h, transform=fig.transFigure, color=c))
    fig.text(x + 0.012, y0 + h - 0.025, lab, fontsize=12, color=GREY)
    fig.text(x + 0.012, y0 + 0.033, big, fontsize=28, weight="bold", color=c)
    fig.text(x + 0.012, y0 + 0.012, small, fontsize=9.5, color=GREY)
fig.text(0.02, 0.785, "Headline numbers: full GPU run (population 100 × 200 generations, 500 test scenarios), 19 Dec 2026.  "
         f"Panels A–F: TEST 3 = new random seed {SEED}, demand ×{GROWTH}, {TAG}, 22 Dec 2026.", fontsize=10, color=GREY, style="italic")

# ---- row 2: the simulator on the busiest held-out day (Visual 1)
t = int(np.argmax(hour_unmet[0]))
gs = fig.add_gridspec(2, 4, left=0.03, right=0.985, top=0.69, bottom=0.05, hspace=0.38, wspace=0.22, width_ratios=[1, 1, 1.25, 1.05])
size = 4 + 2.2 * np.sqrt(cap)
for i, name in enumerate(("A  No new ports", f"B  Your plan (+{int(plan.sum())} ports, {int((plan > 0).sum())} zones)")):
    a = fig.add_subplot(gs[0, i]); a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values(): s.set_visible(True); s.set_color("#cbd5e0")
    a.scatter(xy[:, 0], xy[:, 1], s=size, c=util[i, t], cmap="YlOrRd", vmin=0, vmax=1, edgecolors="none")
    m = absorbed[i, t] > 0.5; a.scatter(xy[m, 0], xy[m, 1], s=25 + 40 * np.sqrt(absorbed[i, t, m]), facecolors="none", edgecolors=BLUE, lw=1.4)
    m = left[i, t] > 0.05; a.scatter(xy[m, 0], xy[m, 1], s=20 + 45 * np.sqrt(left[i, t, m]), marker="x", c="#9b2c2c", lw=2)
    if i == 1:
        m = plan > 0; a.scatter(xy[m, 0], xy[m, 1], s=size[m] + 60, facecolors="none", edgecolors=GREEN, lw=2)
    a.set_title(name, fontsize=12)
    a.text(0.02, 0.02, f"{t:02d}:00 · unmet this hour {hour_unmet[i, t]:.0f} · whole day {hour_unmet[i].sum():.0f}", transform=a.transAxes, fontsize=10, color="#9b2c2c")
fig.legend(handles=[Line2D([], [], marker="o", ls="", color="#e53e3e", label="zone: colour = share of piles in use"),
                    Line2D([], [], marker="o", ls="", mfc="none", mec=BLUE, label="takes drivers from full neighbours (≤ 5 km)"),
                    Line2D([], [], marker="x", ls="", color="#9b2c2c", label="drivers left without a charger"),
                    Line2D([], [], marker="o", ls="", mfc="none", mec=GREEN, mew=2, label="zone with new ports")],
           loc="upper left", bbox_to_anchor=(0.03, 0.765), ncol=4, fontsize=10, frameon=False)
a = fig.add_subplot(gs[0, 2])
for i, (c, lab) in enumerate(((GREY, "no new ports"), (GREEN, "your plan"))):
    a.plot(range(24), hour_unmet[i], color=c, lw=2.4, label=lab)
a.fill_between(range(24), hour_unmet[1], hour_unmet[0], color=GREEN, alpha=0.12)
a.axvline(t, color=INK, lw=1, ls=":"); a.set_xlim(0, 23); a.set_xticks(range(0, 24, 3))
a.set_xlabel("hour of the day"); a.set_ylabel("unmet port-hours")
a.set_title(f"C  Unmet charging by hour ({day}, ×{GROWTH})", fontsize=12); a.legend(frameon=False)
red_pct = 100 * (1 - hour_unmet[1].sum() / hour_unmet[0].sum())
a.text(0.98, 0.92, f"−{red_pct:.0f}% that day", transform=a.transAxes, ha="right", fontsize=13, weight="bold", color=GREEN)

# ---- pipeline box (top right)
a = fig.add_subplot(gs[0, 3]); a.axis("off"); a.set_title("How it works", fontsize=12)
steps = [("1 Data", "UrbanEV, 181 days × 24 h × 275 zones", "#4a5568"),
         ("2 Learn", "XGBoost AFT: demand hidden by full chargers", "#6b46c1"),
         ("3 Imagine", "future days × growth ×1.1 / 1.3 / 1.75", BLUE),
         ("4 Simulate", "full zone → drivers try zones ≤ 5 km", "#0f766e"),
         ("5 Optimise", "NSGA-II, 277 genes, greedy-seeded (pymoo)", ORANGE),
         ("8 Decide", "knee of the Pareto front → layout, table, map", GREEN),
         ("↺ Adapt", "new month of data → refit → re-plan (E10)", BLUE)]
for j, (k_, txt_, c) in enumerate(steps):
    y = 0.93 - j * 0.135
    a.add_patch(FancyBboxPatch((0.0, y - 0.085), 0.27, 0.1, boxstyle="round,pad=0,rounding_size=0.02", transform=a.transAxes, color=c))
    a.text(0.135, y - 0.035, k_, transform=a.transAxes, ha="center", va="center", color="white", fontsize=10.5, weight="bold")
    a.text(0.30, y - 0.035, txt_, transform=a.transAxes, va="center", fontsize=9.5, color=INK)

# ---- row 3: NSGA-II (Visual 2)
for i, (c_, name) in enumerate(((cbS, "D  NSGA-II seeded with greedy plans"), (cbU, "E  NSGA-II from random plans"))):
    a = fig.add_subplot(gs[1, i]); F = c_.F[-1]; k_ = op.nondominated(F)
    a.plot(Fg[:, 2], Fg[:, 0], "-o", color=RED, ms=4, lw=1.6, label="greedy path")
    a.scatter(F[k_][:, 2], F[k_][:, 0], s=22, c=BLUE, label="final Pareto front", zorder=3)
    a.scatter([0], [f0], marker="s", c=INK, s=36, label="no new ports")
    a.set_yscale("log"); a.set_xlabel("cost (ports + 15 × zones)"); a.set_ylabel("mean unmet, port-h/day")
    a.set_title(name, fontsize=12); a.text(0.97, 0.9, f"HV {c_.hv[-1]:.3f}", transform=a.transAxes, ha="right", fontsize=12, weight="bold", color=BLUE)
    if i == 0: a.legend(frameon=False, fontsize=9, loc="lower left")
a = fig.add_subplot(gs[1, 2])
a.plot(cbS.ev, cbS.hv, color=BLUE, lw=2.4, label="NSGA-II seeded"); a.plot(cbU.ev, cbU.hv, color=GREY, lw=2.4, label="NSGA-II unseeded")
a.axhline(hv_g, color=RED, ls="--", lw=1.4, label=f"greedy plans alone ({hv_g:.3f})")
a.set_ylim(0, 1); a.set_xlabel("evaluations"); a.set_ylabel("hypervolume (higher = better)")
a.set_title("F  Search progress", fontsize=12); a.legend(frameon=False, loc="lower right")

# ---- honest findings box (bottom right)
a = fig.add_subplot(gs[1, 3]); a.axis("off"); a.set_title("What the results say (full run)", fontsize=12)
notes = ["✔ Seeded NSGA-II gives the best set of trade-offs (30/30 seeds vs greedy).",
         "✔ The chosen plan cuts unmet charging by 59% on real days.",
         "✔ The system re-plans when new data arrive (E10).",
         "● Greedy is slightly lower on shortage at equal ports;\n   NSGA-II is cheaper (fewer zones) and gives a full front.",
         "● The censored model ties simple ones at today's\n   low censoring (0.33% of cells).",
         "● Biggest assumption: how far drivers will go (σ)."]
for j, n in enumerate(notes):
    a.text(0.0, 0.94 - j * 0.165, n, transform=a.transAxes, va="top", fontsize=10.2, color=GREEN if n.startswith("✔") else ORANGE)
out = cfg.OUT_DIR / "visuals_test3"; out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / "dashboard_3.png", dpi=220, bbox_inches="tight", facecolor="white")
plt.show()
import shutil; shutil.copy(out / "dashboard_3.png", "/kaggle/working/dashboard_3.png"); os.chdir("/kaggle/working")
print(f"saved dashboard_3.png  ({time.time()-T0:.0f} s in total)")
from IPython.display import FileLink; display(FileLink("dashboard_3.png"))
