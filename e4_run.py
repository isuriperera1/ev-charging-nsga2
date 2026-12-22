"""E4: NSGA-II (seeded / unseeded) vs random search, many independent seeds, ONE shared optimisation scenario set.
Each finished (method, seed) is appended to a .jsonl file, so the run can be stopped and resumed. Run two copies, one per GPU.
  python e4_run.py --seeds 0:15 --gpu 0 --out e4_a.jsonl --constants
  python e4_run.py --seeds 15:30 --gpu 1 --out e4_b.jsonl
"""
import os, sys, json, time, argparse, pathlib
p = argparse.ArgumentParser()
p.add_argument("--seeds", default="0:30"); p.add_argument("--gpu", default=None); p.add_argument("--out", default="e4.jsonl")
p.add_argument("--methods", default="unseeded,seeded,random"); p.add_argument("--constants", action="store_true")
p.add_argument("--S_opt", type=int, default=None); p.add_argument("--S_final", type=int, default=None)
p.add_argument("--gens", type=int, default=None); p.add_argument("--pop", type=int, default=None)
p.add_argument("--device", default="cuda")
a = p.parse_args()
if a.gpu is not None:
    os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu                      # must be set before torch is imported
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np, torch
import config as cfg
from src import optimise as op
from src.world import World

S_opt, S_final = a.S_opt or cfg.S_OPT, a.S_final or cfg.S_FINAL
gens, pop = a.gens or cfg.N_GEN, a.pop or cfg.POP_SIZE
dev = "cuda" if torch.cuda.is_available() and a.device == "cuda" else "cpu"
lo, hi = map(int, a.seeds.split(":"))
out = pathlib.Path(cfg.OUT_DIR); out.mkdir(parents=True, exist_ok=True); out = out / a.out
done = set()
if out.exists():
    for line in out.read_text().splitlines():
        r = json.loads(line); done.add((r["method"], r["seed"]))

T0 = time.time()
W = World(cfg, dev, "cuda" if dev == "cuda" else "cpu")
inst = W.instance(S_opt, 0)                   # ONE optimisation scenario set for every method and seed (C6)
fin = W.instance(S_final, 1000, held_out=True)  # fresh final scenarios from held-out conditions
xg, path = op.greedy_path(inst)
seeds = [path[m] for m in sorted(path)]
print(f"[{a.out}] set-up {time.time()-T0:.0f}s on {dev}; seeds {lo}:{hi}; S_opt {S_opt}, S_final {S_final}, pop {pop}, gens {gens}", flush=True)


def log(rec):
    with open(out, "a") as f:
        f.write(json.dumps(rec) + "\n")


def score(method, seed, F_opt, X, hv_log, secs):
    Ff = fin.evaluate(X.to(torch.float64).to(dev))
    k = int(np.argmin(Ff[:, 0]))
    log(dict(method=method, seed=seed, hv_final=op.hypervolume(Ff, fin), hv_opt=op.hypervolume(F_opt, inst),
             best_unmet_final=float(Ff[k, 0]), cvar_at_best=float(Ff[k, 1]), cost_at_best=float(Ff[k, 2]),
             n_layouts=len(X), secs=secs, hv_log=[[int(n), float(h)] for n, h in hv_log], front_final=Ff.tolist()))


if a.constants and ("greedy", 0) not in done:
    X = torch.stack(seeds); score("greedy", 0, inst.evaluate(X.to(torch.float64).to(dev)), X, [], 0.0)
    X = op.proportional(inst)[None]; score("proportional", 0, inst.evaluate(X.to(dev)), X, [], 0.0)
    X = torch.zeros(1, inst.Z, dtype=torch.float64); score("none", 0, inst.evaluate(X.to(dev)), X, [], 0.0)

for seed in range(lo, hi):
    for m in a.methods.split(","):
        if (m, seed) in done:
            continue
        t = time.time()
        if m == "random":
            F, X = op.random_search(inst, pop * gens, seed); hv_log = []
        else:
            F, X, hv_log = op.nsga2(inst, seed, pop=pop, gens=gens, seeds=seeds if m == "seeded" else None)
        score(m, seed, F, X, hv_log, time.time() - t)
        print(f"[{a.out}] seed {seed} {m}: {time.time()-t:.0f}s  (elapsed {(time.time()-T0)/60:.1f} min)", flush=True)
print(f"[{a.out}] finished in {(time.time()-T0)/60:.1f} min", flush=True)
