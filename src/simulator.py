"""MODULE 4 - simulator (fitness core). Behavioural and capacity-conserving. Runs on CPU or GPU (PyTorch).

Input : layouts x (P, Z) or (Z,) = new ports per zone; load L (S, 24, Z) in piles; piles cap (Z,);
        adjacency A (Z, Z) (1 = within the spill radius); sigma (share of overflow willing to go elsewhere).
Output: daily unmet port-hours, shape (P, S); objectives (P, 3) = [mean unmet, CVaR, cost].

Rules, for one scenario-hour (all tensor operations, so P x S x 24 hours run in one call):
  1. served = min(L, C) with C = cap + x;  overflow O = L - served;  spare R = C - served.
  2. Only sigma*O is willing to spill; (1 - sigma)*O is lost at once.
  3. `rounds` passes. Each zone offers its willing overflow to neighbours in proportion to their spare;
     a neighbour accepts at most its spare (pro-rata among senders). Spare is never used twice.
  4. unmet = remaining willing overflow + the lost share.
"""
import math
import torch


def prepare(L, cap, A, device="cpu", dtype=torch.float32):
    t = lambda a: torch.as_tensor(a, dtype=dtype, device=device)
    return t(L), t(cap), t(A)


def _eps(dtype):
    return 1e-12 if dtype == torch.float64 else 1e-7


def simulate(x, L, cap, A, sigma=0.8, rounds=3, detail=False, chunk=None):
    """Daily unmet port-hours (P, S). `detail=True` also returns per-zone flows (for tests; single chunk)."""
    x = torch.as_tensor(x, dtype=L.dtype, device=L.device)
    single = x.dim() == 1
    if single:
        x = x[None]
    P, (S, H, Z) = x.shape[0], L.shape
    chunk = chunk or max(1, int(2.0e7 // (S * H * Z)))       # keeps a chunk's tensors to ~80 MB each
    out, det = [], None
    for a in range(0, P, chunk):
        u, d = _simulate_chunk(x[a:a + chunk], L, cap, A, sigma, rounds)
        out.append(u)
        det = d
    unmet = torch.cat(out)
    if detail:
        return unmet, det
    return unmet[0] if single else unmet


def _simulate_chunk(x, L, cap, A, sigma, rounds):
    p, (S, H, Z) = x.shape[0], L.shape
    eps = _eps(L.dtype)
    C = (cap[None] + x)[:, None, None, :]                       # (p,1,1,Z)
    Lb = L[None]                                                 # (1,S,H,Z)
    served = torch.minimum(Lb, C)
    O = Lb - served                                              # overflow
    R = C - served                                               # spare
    W = sigma * O                                                # willing to spill
    lost = (1 - sigma) * O
    W0 = W.clone()
    acc_total = torch.zeros_like(R)
    for _ in range(rounds):
        den = R @ A.T                                            # spare reachable from each source
        share = torch.where(den > eps, W / den.clamp_min(eps), torch.zeros_like(W))
        inc = R * (share @ A)                                    # offered to each destination
        acc = torch.minimum(inc, R)                              # accepted <= spare
        a = torch.where(inc > eps, acc / inc.clamp_min(eps), torch.zeros_like(inc))
        moved = share * ((R * a) @ A.T)                          # what each source got rid of
        W = W - moved
        R = R - acc
        acc_total = acc_total + acc
    left = W + lost
    unmet = left.sum(dim=-1).sum(dim=-1)                         # (p,S): sum over zones then hours
    det = dict(served=served, overflow=O, spare0=C - served, absorbed_in=acc_total, moved_out=W0 - W, left=left)
    return unmet, det


def objectives(x, L, cap, A, cfg, sigma=None, rounds=None):
    """(P, 3): mean daily unmet, CVaR of the worst alpha share of scenario days, cost."""
    x = torch.as_tensor(x, dtype=L.dtype, device=L.device)
    if x.dim() == 1:
        x = x[None]
    u = simulate(x, L, cap, A, cfg.SPILL_SHARE if sigma is None else sigma,
                 cfg.SPILL_ROUNDS if rounds is None else rounds)
    k = max(1, math.ceil(cfg.CVAR_ALPHA * u.shape[1]))
    cvar = torch.topk(u, k, dim=1).values.mean(1)
    cost = x.sum(1) + cfg.FIXED_COST * (x > 0).sum(1)
    return torch.stack([u.mean(1), cvar, cost], dim=1)
