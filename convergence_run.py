"""Convergence plot (Week 5, performance evaluation): hypervolume against evaluations for seeded and unseeded NSGA-II,
5 seeds each, default settings (population 100 x 200 generations), on the optimisation scenarios; the greedy layouts' hypervolume
is the dashed line. The log is the optimiser's own `_HVLog` (every 10 generations). About 9-10 min on one T4 (10 runs x ~55 s).
  python convergence_run.py --device cuda            python convergence_run.py --quick   (tiny settings, CPU, ~1 min; shape only)"""
import sys, time, pathlib, argparse, json
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np


def plot(logs, greedy_hv, path, note=""):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9})
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    for name, col in (("seeded", "#1b6ca8"), ("unseeded", "#777777")):
        L = logs[name]; k = min(len(l) for l in L)
        ev = np.array([e for e, _ in L[0][:k]]); H = np.array([[h for _, h in l[:k]] for l in L])
        ax.fill_between(ev, H.min(0), H.max(0), color=col, alpha=0.18, lw=0)
        ax.plot(ev, np.median(H, 0), color=col, lw=2, label=f"{name} NSGA-II (median, min-max band, {len(L)} seeds)")
    ax.axhline(greedy_hv, color="crimson", ls="--", lw=1.2, label="greedy layouts alone")
    ax.set_xlabel("evaluations (layouts scored)"); ax.set_ylabel("hypervolume, optimisation scenarios")
    ax.set_title("Convergence of NSGA-II" + note, loc="left", fontsize=9); ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.margins(x=0.02); fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--device", default="cuda"); ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--quick", action="store_true"); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    import torch, config as cfg
    from src import optimise as op
    from src.world import World
    dev = "cuda" if torch.cuda.is_available() and a.device == "cuda" and not a.quick else "cpu"
    if a.quick: cfg.ML_SCALES = (0.3,)
    S_opt, pop, gens, kw = (20, 30, 20, dict(chunk=20, ncand=20)) if a.quick else (cfg.S_OPT, cfg.POP_SIZE, cfg.N_GEN, dict(chunk=10, ncand=40))
    out = pathlib.Path(a.out or pathlib.Path(cfg.OUT_DIR) / ("convergence_quick" if a.quick else "convergence")); out.mkdir(parents=True, exist_ok=True)
    T0 = time.time(); W = World(cfg, dev, dev); inst = W.instance(S_opt, 0)
    _, path = op.greedy_path(inst, levels=10, **kw); G = torch.stack([path[m] for m in sorted(path)])
    ghv = op.hypervolume(inst.evaluate(G.to(torch.float64).to(dev)), inst)
    print(f"device {dev}; population {pop} x {gens} generations, {a.seeds} seeds, S = {S_opt}; greedy layouts HV {ghv:.4f}; setup {time.time()-T0:.0f}s", flush=True)
    logs = {"seeded": [], "unseeded": []}; fin = {"seeded": [], "unseeded": []}
    for s in range(a.seeds):
        for name in logs:
            t = time.time(); F, X, hv = op.nsga2(inst, s, pop=pop, gens=gens, seeds=list(G) if name == "seeded" else None)
            logs[name].append([[int(e), float(h)] for e, h in hv]); fin[name].append(logs[name][-1][-1][1])
            print(f"  seed {s} {name:8s}: final HV {fin[name][-1]:.4f}, {time.time()-t:.0f}s", flush=True)
    json.dump(dict(greedy_hv=ghv, logs=logs, pop=pop, gens=gens), open(out / "convergence.json", "w"))
    plot(logs, ghv, out / "convergence.png", " (QUICK settings, shape only)" if a.quick else "")
    print("\nMedian hypervolume at the first / middle / last logged point (evaluations):")
    for name in logs:
        k = min(len(l) for l in logs[name]); H = np.array([[h for _, h in l[:k]] for l in logs[name]]); ev = [e for e, _ in logs[name][0][:k]]
        print(f"  {name:8s}: " + "  ".join(f"{ev[i]} evals {np.median(H[:, i]):.4f}" for i in (0, k // 2, k - 1)))
    print(f"  final HV, mean (sd): seeded {np.mean(fin['seeded']):.4f} ({np.std(fin['seeded']):.4f}), unseeded {np.mean(fin['unseeded']):.4f} ({np.std(fin['unseeded']):.4f}); greedy {ghv:.4f}")
    print(f"saved convergence.png and convergence.json in {out}; total {time.time()-T0:.0f}s")
