# ===== Visual 2: watch NSGA-II build its Pareto front, seeded vs unseeded (about 5-6 min on GPU, full settings) =====
import os, sys, numpy as np, torch, matplotlib.pyplot as plt
from matplotlib import animation
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.optimize import minimize
from pymoo.core.callback import Callback
ROOT = os.environ.get("CW_ROOT", "/kaggle/working/demo")
sys.path.insert(0, ROOT); os.chdir(ROOT)
import config as cfg
cfg.ML_SCALES = (0.3,)                       # use the AFT spread the full run chose (as the quick demo does)
from src.world import World
from src import optimise as op
POP, GENS, S = 100, 200, 100                # the real settings (population 100 x 200 generations, 100 scenarios)
W = World(cfg, "cuda", "cuda")               # modules 1-2: data + AFT demand model (GPU)
inst = W.instance(S, 0)                      # module 3: search scenarios
_, path = op.greedy_path(inst, levels=10, chunk=20, ncand=20)        # greedy plans (also the seeds)
G = torch.stack([path[m] for m in sorted(path)]).to(torch.float64)
Fg = inst.evaluate(G.to(inst.dev)); hv_g = op.hypervolume(Fg, inst); f0 = float(inst.f0[0])

class Snap(Callback):                        # records the whole population after every generation
    def __init__(s): super().__init__(); s.F, s.hv, s.ev = [], [], []
    def notify(s, a):
        s.F.append(a.pop.get("F").copy()); s.hv.append(op.hypervolume(a.opt.get("F"), inst)); s.ev.append(a.evaluator.n_eval)

def run(seeded, seed=0):                     # same NSGA-II settings as src/optimise.py (SBX 0.9 / 15, PM 20)
    init = np.random.default_rng(seed).random((POP, inst.dec.n_var))
    if seeded:
        init[:len(G)] = inst.dec.encode(G.to(inst.dev)).cpu().numpy()
    cb = Snap()
    alg = NSGA2(pop_size=POP, sampling=init, crossover=SBX(prob=0.9, eta=15), mutation=PM(eta=20), eliminate_duplicates=True)
    minimize(op._Prob(inst), alg, ("n_gen", GENS), seed=seed, verbose=False, callback=cb)
    return cb

cbS, cbU = run(True), run(False)
print(f"final hypervolume: seeded {cbS.hv[-1]:.3f}, unseeded {cbU.hv[-1]:.3f}, greedy plans alone {hv_g:.3f}  "
      f"(full settings, optimisation scenarios; report values on held-out: 0.95 / 0.80 / 0.92)")
# ---- draw: the population each generation, seeded vs unseeded, plus hypervolume
fig, ax = plt.subplots(1, 3, figsize=(15, 5.2), gridspec_kw=dict(width_ratios=[1, 1, 0.9], wspace=0.28))
allF = np.concatenate([np.concatenate(c.F) for c in (cbS, cbU)] + [Fg])
xlim = (0, allF[:, 2].max() * 1.05); ylim = (max(1.0, allF[:, 0].min() * 0.8), max(f0, allF[:, 0].max()) * 1.25)
sc_, nd_ = [], []
for i, (a, title) in enumerate(zip(ax[:2], ("NSGA-II seeded with greedy plans", "NSGA-II from random plans"))):
    a.plot(Fg[:, 2], Fg[:, 0], "-o", color="#c53030", ms=4, lw=1.6, label="greedy path", zorder=3)
    a.scatter([0], [f0], marker="s", c="#1a202c", s=40, label="no new ports", zorder=4)
    sc_.append(a.scatter([], [], s=18, c="#cbd5e0", label="population", zorder=1))
    nd_.append(a.scatter([], [], s=30, c="#2b6cb0", label="current Pareto front", zorder=2))
    a.set_xlim(*xlim); a.set_ylim(*ylim); a.set_yscale("log")
    a.set_xlabel("cost (ports + 15 x zones expanded)"); a.set_ylabel("mean unmet, port-hours/day")
    a.set_title(title, loc="left", fontsize=12); a.spines[["top", "right"]].set_visible(False)
ax[0].legend(frameon=False, fontsize=9, loc="upper right")
evS, evU = np.array(cbS.ev), np.array(cbU.ev)
ax[2].axhline(hv_g, color="#c53030", ls="--", lw=1.4, label=f"greedy plans alone ({hv_g:.3f})")
lS, = ax[2].plot([], [], color="#2b6cb0", lw=2.2, label="seeded")
lU, = ax[2].plot([], [], color="#718096", lw=2.2, label="unseeded")
ax[2].set_xlim(0, max(evS.max(), evU.max())); ax[2].set_ylim(0, 1.02 * max(max(cbS.hv), max(cbU.hv), hv_g))
ax[2].set_xlabel("evaluations"); ax[2].set_ylabel("hypervolume (higher = better)")
ax[2].set_title("Search progress", loc="left", fontsize=12); ax[2].legend(frameon=False, fontsize=9, loc="lower right")
ax[2].spines[["top", "right"]].set_visible(False)
sup = fig.suptitle("", fontsize=14, x=0.08, ha="left", y=1.0)
frames = list(range(0, len(cbS.F), 5)) + [len(cbS.F) - 1] * 6          # every 5th generation, then hold the end

def frame(g):
    for i, c in enumerate((cbS, cbU)):
        F = c.F[g]; k = op.nondominated(F)
        sc_[i].set_offsets(F[:, [2, 0]]); nd_[i].set_offsets(F[k][:, [2, 0]])
    lS.set_data(evS[:g + 1], cbS.hv[:g + 1]); lU.set_data(evU[:g + 1], cbU.hv[:g + 1])
    sup.set_text(f"NSGA-II at generation {g + 1} of {len(cbS.F)}  ·  hypervolume seeded {cbS.hv[g]:.3f}, unseeded {cbU.hv[g]:.3f}")
    return sc_ + nd_ + [lS, lU, sup]

ani = animation.FuncAnimation(fig, frame, frames=frames, interval=250, blit=False)
out = cfg.OUT_DIR / "visuals"; out.mkdir(parents=True, exist_ok=True)
ani.save(out / "nsga2_evolution.gif", writer=animation.PillowWriter(fps=5), dpi=75)
frame(len(cbS.F) - 1); fig.savefig(out / "nsga2_final_generation.png", dpi=150, bbox_inches="tight")
print("saved:", out / "nsga2_evolution.gif", "and", out / "nsga2_final_generation.png")
plt.close(fig)
from IPython.display import Image, display
display(Image(filename=str(out / "nsga2_evolution.gif")))
