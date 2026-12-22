"""MODULE 6 - bound scorer: how much unmet load would remain if drivers were redistributed PERFECTLY?

Same set-up as the simulator, but the spill-over is solved exactly with max-flow instead of 3 proportional rounds:
  source -> overflow zone i      capacity sigma * overflow_i      (the rest, (1 - sigma) * overflow_i, is lost at once)
  overflow zone i -> zone j      unlimited, for zones within the spill radius (A_ij = 1)
  zone j -> sink                 capacity spare_j
unmet = total overflow - max flow.  No procedure can do better under these rules, so this is an OPTIMISTIC BOUND:
the simulator's unmet load should never fall below it. Capacities are scaled by `scale` and rounded to integers
(scipy needs integers); the rounding error is about 1/(2*scale) pile per node.
Runs on the CPU; one max-flow per scenario-hour that has any overflow.
"""
import math
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow

INF = 10 ** 9


def bound_unmet(L, cap, x, A, sigma=0.8, scale=100):
    """Daily unmet port-hours (S,) under perfect redistribution. L (S, H, Z) piles; x (Z,) new ports; A (Z, Z) 0/1."""
    L, cap, A = np.asarray(L, float), np.asarray(cap, float), np.asarray(A) > 0
    C = cap + np.asarray(x, float)
    served = np.minimum(L, C)
    O, R = L - served, C - served
    S, H, _ = L.shape
    out = np.zeros(S)
    for s in range(S):
        total = 0.0
        for h in range(H):
            o = O[s, h]
            src = np.flatnonzero(o > 1e-9)
            if len(src) == 0:
                continue
            r = R[s, h]
            reach = A[src].any(axis=0) & (r > 1e-9)
            dst = np.flatnonzero(reach)
            over = o[src].sum()
            if len(dst) == 0:
                total += over
                continue
            ns, nd = len(src), len(dst)
            ii, jj = np.nonzero(A[np.ix_(src, dst)])
            rows = np.concatenate([np.zeros(ns, int), 1 + ii, 1 + ns + np.arange(nd)])
            cols = np.concatenate([1 + np.arange(ns), 1 + ns + jj, np.full(nd, ns + nd + 1)])
            cap_ = np.concatenate([np.rint(sigma * o[src] * scale), np.full(len(ii), INF), np.rint(r[dst] * scale)])
            g = csr_matrix((cap_.astype(np.int32), (rows, cols)), shape=(ns + nd + 2, ns + nd + 2))
            flow = maximum_flow(g, 0, ns + nd + 1).flow_value / scale
            total += over - flow
        out[s] = total
    return out


def bound_objectives(L, cap, x, A, cfg, sigma=None, scale=100):
    """(mean daily unmet, CVaR of the worst alpha share of scenario days) under perfect redistribution."""
    u = bound_unmet(L, cap, x, A, cfg.SPILL_SHARE if sigma is None else sigma, scale)
    k = max(1, math.ceil(cfg.CVAR_ALPHA * len(u)))
    return float(u.mean()), float(np.sort(u)[-k:].mean())
