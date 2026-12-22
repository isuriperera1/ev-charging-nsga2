"""Demo trace: ONE NSGA-II generation, step by step, on the real model (for the demonstration and the viva).
Shows initial population -> binary tournament selection -> SBX crossover -> polynomial mutation -> decoder (constraint handling)
-> evaluation -> survival (merge parents + offspring, keep the best by rank and crowding distance).
Steps 2-4 call the very same pymoo operator objects the optimiser uses, on a small sample of the population;
the full offspring set in steps 5-6 comes from pymoo's own mating. Population 8, S = 20 scenarios: about 30 s on CPU.
  python demo_trace.py            (real model)        python demo_trace.py --toy   (tiny self-test, no data needed)"""
import sys, pathlib, argparse
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
from pymoo.algorithms.moo.nsga2 import NSGA2, binary_tournament
from pymoo.core.population import Population
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.util.dominator import Dominator
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

FN = ("f1 mean unmet", "f2 CVaR", "f3 cost")


def trace_generation(problem, init, pop_size, gene_names, decode=None, B=None, cap=None, seed=0, n_tour=4, eta_c=15, eta_m=20, fixed_cost=15, out=print):
    alg = NSGA2(pop_size=pop_size, sampling=init, crossover=SBX(prob=0.9, eta=eta_c), mutation=PM(eta=eta_m), eliminate_duplicates=True)
    alg.setup(problem, termination=("n_gen", 2), seed=seed, verbose=False)
    alg.next()                                           # generation 1: evaluate the initial population and rank it
    pop = alg.pop; F = pop.get("F"); X = pop.get("X"); rk = pop.get("rank"); cd = pop.get("crowding")
    sh = [i for i in range(len(gene_names))]             # genes to display
    row = lambda x: "  ".join(f"{gene_names[i]} {x[i]:.3f}" for i in sh)

    out("\n[1] INITIAL POPULATION (rank 0 = non-dominated; crowding = how isolated the plan is on the front, inf = boundary plan)")
    out(f"  {'#':>2s} {FN[0]:>14s} {FN[1]:>10s} {FN[2]:>9s} {'rank':>5s} {'crowding':>9s}")
    for i in range(len(pop)):
        out(f"  {i:2d} {F[i,0]:14.1f} {F[i,1]:10.1f} {F[i,2]:9.0f} {int(rk[i]):5d} {cd[i]:9.2f}")

    out(f"\n[2] SELECTION: binary tournament ('{alg.tournament_type}'): two random plans meet; the one that dominates wins; if neither dominates, the larger crowding distance wins")
    rng = np.random.default_rng(seed + 1)
    pairs = np.array([rng.choice(len(pop), 2, replace=False) for _ in range(n_tour)])
    win = binary_tournament(pop, pairs, algorithm=alg)[:, 0]
    for (a, b), w in zip(pairs, win):
        rel = Dominator.get_relation(F[a], F[b])
        why = f"#{a} dominates #{b}" if rel == 1 else f"#{b} dominates #{a}" if rel == -1 else f"neither dominates; crowding {cd[a]:.2f} vs {cd[b]:.2f}"
        out(f"  #{a} vs #{b}: winner #{w}  ({why})")

    out("\n[3] CROSSOVER: SBX (probability 0.9, eta 15) on the winners; the children's genes stay close to their parents' genes")
    par = pop[win.reshape(-1, 2)]; kids = alg.mating.crossover(problem, par, algorithm=alg)
    pa, pb = par[0][0].X, par[0][1].X; nm = len(par); ca, cb = kids[0].X, kids[nm].X   # pymoo lists all first children, then all second children
    out(f"  parent A #{win[0]}: {row(pa)}\n  parent B #{win[1]}: {row(pb)}\n  child 1       : {row(ca)}\n  child 2       : {row(cb)}")
    same = np.allclose(ca, pa) and np.allclose(cb, pb) or np.allclose(ca, pb) and np.allclose(cb, pa)
    if same: out("  (this pair was copied unchanged: crossover is applied with probability 0.9)")

    out("\n[4] MUTATION: polynomial mutation (eta 20), each gene changes with probability 1 / number of genes, so about one gene per child (all four children below)")
    before = np.array([k_.X.copy() for k_ in kids])           # pymoo mutates in place, so keep a copy to compare
    mut = alg.mating.mutation(problem, kids, algorithm=alg)
    for k in range(len(kids)):
        ch = np.flatnonzero(~np.isclose(mut[k].X, before[k]))
        out(f"  child {k+1}: {len(ch)} of {len(before[k])} genes changed" + (f", e.g. gene {ch[0]}: {before[k][ch[0]]:.3f} -> {mut[k].X[ch[0]]:.3f}" if len(ch) else ""))

    if decode is not None:
        out(f"\n[5] CONSTRAINT HANDLING: the decoder turns any genome into whole ports, so the budget B = {B} and the per-zone caps hold by construction")
        n = len(X[0])
        g_full = np.ones(n); g_full[1] = 0.0                     # spend everything, no zone switched off
        g_off = np.full(n, 0.2); g_off[0] = 0.9; g_off[1] = 0.5   # every weight below the threshold
        for name, g in (("mutated child 1", mut[0].X), ("budget gene 1.0, all weights 1.0", g_full), ("all weights below the threshold", g_off)):
            x = decode(g); ratio = float(np.max(x / np.maximum(cap, 1)))
            out(f"  {name:34s}: {int(x.sum()):5d} ports (<= B: {x.sum() <= B}), {int((x > 0).sum()):3d} zones, cost {int(x.sum() + fixed_cost * (x > 0).sum()):5d}, fullest zone {100*ratio:.0f}% of its cap (<= 100%: {ratio <= 1 + 1e-9})")

    out("\n[6] SURVIVAL: evaluate a full set of offspring, merge parents + offspring, keep the best %d by rank, then crowding distance" % pop_size)
    offs = alg.mating(problem, pop, pop_size, algorithm=alg); alg.evaluator.eval(problem, offs)
    merged = Population.merge(pop, offs)
    for i, ind in enumerate(merged): ind.set("tag", i)
    surv = alg.survival.do(problem, merged, n_survive=pop_size, algorithm=alg); keep = set(int(t) for t in surv.get("tag"))
    Fm = merged.get("F"); rank_m = NonDominatedSorting().do(Fm, return_rank=True)[1]
    out(f"  {'#':>2s} {'from':>9s} {FN[0]:>14s} {FN[1]:>10s} {FN[2]:>9s} {'rank':>5s}  kept")
    for i in range(len(merged)):
        out(f"  {i:2d} {'parent' if i < pop_size else 'offspring':>9s} {Fm[i,0]:14.1f} {Fm[i,1]:10.1f} {Fm[i,2]:9.0f} {int(rank_m[i]):5d}  {'yes' if i in keep else 'no'}")
    kp = sum(1 for t in keep if t < pop_size)
    out(f"  survivors: {kp} parents + {len(keep) - kp} offspring (parents and offspring compete on equal terms: best rank first, crowding distance breaks ties on the last front, so good plans are never lost)")
    return alg


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--toy", action="store_true"); ap.add_argument("--device", default="cpu")
    ap.add_argument("--pop", type=int, default=8); ap.add_argument("--S_opt", type=int, default=20); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.toy:
        from pymoo.core.problem import Problem
        Z, Bt = 6, 12
        class Toy(Problem):
            def __init__(s): super().__init__(n_var=Z + 2, n_obj=3, xl=0, xu=1)
            def _evaluate(s, X, out, *a_, **k): out["F"] = np.column_stack([10 * (1 - X[:, 0]), X[:, 2:].sum(1) * 5, X[:, 0] * Bt])
        capz = np.array([4, 8, 6, 5, 5, 5.0])
        def dec(g):
            s = np.maximum(g[2:] - g[1], 0); t = np.floor(g[0] * Bt)
            return np.minimum(np.floor(s / s.sum() * t), capz) if s.sum() > 0 else np.zeros(Z)
        init = np.random.default_rng(a.seed).random((a.pop, Z + 2))
        trace_generation(Toy(), init, a.pop, ["g0 budget", "g1 thresh", "w_0", "w_1"], decode=dec, B=Bt, cap=capz, seed=a.seed)
        sys.exit()
    import torch, config as cfg
    from src import optimise as op
    from src.world import World
    if not (cfg.DATA_DIR / "occupancy.csv").exists():
        sys.exit(f"Data not found at {cfg.DATA_DIR} (see README)")
    dev = "cuda" if a.device == "cuda" and torch.cuda.is_available() else "cpu"
    cfg.ML_SCALES = (0.3,)                                   # as in the quick demo: use the sigma the full run selected
    W = World(cfg, dev, dev); inst = W.instance(a.S_opt, 0)
    _, path = op.greedy_path(inst, levels=10, chunk=20, ncand=20); marks = sorted(path)
    pick = [marks[i] for i in np.linspace(1, len(marks) - 1, 4).astype(int)]
    G = torch.stack([path[m] for m in pick])
    init = np.random.default_rng(a.seed).random((a.pop, inst.dec.n_var)); init[:len(G)] = inst.dec.encode(G).cpu().numpy()
    print(f"one generation of NSGA-II, population {a.pop} (4 greedy-seeded plans + {a.pop - 4} random), S = {a.S_opt} scenarios, budget B = {inst.B} ports")
    dec = lambda g: inst.dec.decode(torch.as_tensor(g, dtype=torch.float64, device=dev))[0].cpu().numpy()
    names = ["g0 budget share", "g1 threshold", "w_zone0", "w_zone1"]
    trace_generation(op._Prob(inst), init, a.pop, names, decode=dec, B=inst.B, cap=inst.dec.cap.cpu().numpy(), seed=a.seed, fixed_cost=cfg.FIXED_COST)
