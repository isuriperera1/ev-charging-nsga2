"""MODULE 5 - optimiser: NSGA-II over the 277-gene chromosome, plus the baselines it is compared with.

Instance   : everything one run needs (scenario load, capacities, neighbours, budget, decoder) on one device.
nsga2()    : NSGA-II (pymoo). A whole population is decoded and scored on the GPU in one call per generation.
greedy_path: marginal-gain greedy on mean unmet load; returns a layout at every 10% of the budget (seeds + E5 plot).
proportional, random_search: the other baselines (random search gets the same number of evaluations as NSGA-II).
hypervolume: objectives normalised by (no-new-ports mean, no-new-ports CVaR, max cost); reference point 1.1.
"""
import numpy as np
import torch
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.callback import Callback
from pymoo.core.problem import Problem
from pymoo.indicators.hv import HV
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.optimize import minimize
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

from .decoder import Decoder
from .simulator import objectives, prepare


class Instance:
    def __init__(self, cfg, piles, A, L, device="cpu"):
        self.cfg, self.dev = cfg, device
        self.piles = np.asarray(piles, float)
        self.Z = len(self.piles)
        self.B = int(cfg.BUDGET_SHARE * self.piles.sum())
        self.Lt, self.ct, self.At = prepare(L, self.piles, A, device)
        self.dec = Decoder(self.piles, self.B, cfg.CAP_MULT, device)
        self.f0 = self.evaluate(torch.zeros(1, self.Z, dtype=torch.float64, device=device))[0]
        self.scale = np.array([max(self.f0[0], 1e-9), max(self.f0[1], 1e-9),
                               self.B + cfg.FIXED_COST * min(self.Z, self.B)])

    def evaluate(self, layouts):
        """layouts (P, Z) tensor -> objectives (P, 3) numpy float64: mean unmet, CVaR, cost."""
        F = objectives(layouts, self.Lt, self.ct, self.At, self.cfg)
        return F.detach().cpu().double().numpy()

    def evaluate_genomes(self, G):
        return self.evaluate(self.dec.decode(G))

    def norm(self, F):
        return np.asarray(F) / self.scale


def hypervolume(F, inst, ref=1.1):
    Fn = inst.norm(F)
    Fn = Fn[(Fn < ref).all(1)]
    if len(Fn) == 0:
        return 0.0
    return float(HV(ref_point=np.full(3, ref))(Fn))


def nondominated(F):
    return NonDominatedSorting().do(np.asarray(F), only_non_dominated_front=True)


# ----------------------------------------------------------------------------- baselines
def greedy_path(inst, chunk=10, ncand=40, levels=10):
    """Add `chunk` ports at a time to the candidate zone that lowers mean unmet load most.
    Returns (final layout, {budget_used: layout} at each 1/levels of the budget). Stops when nothing improves."""
    dev, Z, B = inst.dev, inst.Z, inst.B
    piles = torch.as_tensor(inst.piles, dtype=inst.Lt.dtype, device=dev)
    cap = inst.dec.cap.to(inst.Lt.dtype)
    x = torch.zeros(Z, dtype=inst.Lt.dtype, device=dev)
    cur = inst.evaluate(x[None])[0, 0]
    marks = sorted({int(round(B * (i + 1) / levels)) for i in range(levels)})
    path = {}
    while x.sum() < B - 1e-9:
        step = float(min(chunk, B - x.sum().item()))
        over = (inst.Lt - (piles + x)).clamp_min(0).sum(dim=(0, 1))                      # unmet pile-hours per zone
        order = torch.argsort(-over)[:ncand]
        order = order[(x[order] + step <= cap[order] + 1e-9) & (over[order] > 0)]
        if len(order) == 0:
            break
        X = x[None].repeat(len(order), 1)
        X[torch.arange(len(order)), order] += step
        f = inst.evaluate(X)[:, 0]
        j = int(np.argmin(f))
        if cur - f[j] <= 1e-6:
            break
        x[order[j]] += step
        cur = f[j]
        used = int(x.sum().item())
        for m in marks:
            if used >= m and m not in path:
                path[m] = x.clone().cpu()
    for m in marks:                                                  # budget levels never reached: the final layout
        path.setdefault(m, x.clone().cpu())
    return x.cpu(), path


def proportional(inst):
    """Split the budget in proportion to each zone's 95th-percentile load, capped at the zone's maximum addition."""
    w = np.quantile(inst.Lt.detach().cpu().numpy().reshape(-1, inst.Z), 0.95, axis=0)
    cap = inst.dec.cap.cpu().numpy()
    x = np.minimum(np.floor(w / w.sum() * inst.B), cap)
    return torch.as_tensor(x, dtype=torch.float64)


def random_search(inst, n_evals, seed, batch=100):
    """Uniform random genomes, decoded and scored; returns the non-dominated (F, layouts) among n_evals."""
    g = torch.Generator().manual_seed(seed)
    Fs, Xs = [], []
    for a in range(0, n_evals, batch):
        G = torch.rand(min(batch, n_evals - a), inst.dec.n_var, dtype=torch.float64, generator=g)
        X = inst.dec.decode(G.to(inst.dev))
        Fs.append(inst.evaluate(X)); Xs.append(X.cpu())
    F, X = np.concatenate(Fs), torch.cat(Xs)
    k = nondominated(F)
    return F[k], X[k]


# ----------------------------------------------------------------------------- NSGA-II
class _Prob(Problem):
    def __init__(self, inst):
        super().__init__(n_var=inst.dec.n_var, n_obj=3, xl=np.zeros(inst.dec.n_var), xu=np.ones(inst.dec.n_var))
        self.inst = inst

    def _evaluate(self, X, out, *a, **k):
        G = torch.as_tensor(X, dtype=torch.float64, device=self.inst.dev)
        out["F"] = self.inst.evaluate_genomes(G)


class _HVLog(Callback):
    def __init__(self, inst, every):
        super().__init__(); self.inst, self.every, self.rows = inst, every, []

    def notify(self, algorithm):
        if algorithm.n_gen % self.every == 0 or algorithm.n_gen == 1:
            self.rows.append((algorithm.evaluator.n_eval, hypervolume(algorithm.opt.get("F"), self.inst)))


def nsga2(inst, seed, pop=100, gens=200, seeds=None, eta_c=15, eta_m=20, log_every=10):
    """Returns (F, layouts (n, Z) tensor, hv_log [(evaluations, HV)])."""
    rng = np.random.default_rng(seed)
    init = rng.random((pop, inst.dec.n_var))
    if seeds is not None and len(seeds):
        S = torch.stack([torch.as_tensor(s, dtype=torch.float64) for s in seeds]).to(inst.dev)
        init[:len(S)] = inst.dec.encode(S).cpu().numpy()[:pop]
    alg = NSGA2(pop_size=pop, sampling=init, crossover=SBX(prob=0.9, eta=eta_c), mutation=PM(eta=eta_m),
                eliminate_duplicates=True)
    cb = _HVLog(inst, log_every)
    res = minimize(_Prob(inst), alg, ("n_gen", gens), seed=seed, verbose=False, callback=cb)
    X = inst.dec.decode(torch.as_tensor(np.atleast_2d(res.X), dtype=torch.float64, device=inst.dev)).cpu()
    return np.atleast_2d(res.F), X, cb.rows
