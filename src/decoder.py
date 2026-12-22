"""MODULE 5 (part) - chromosome decoder: 277 real genes in [0,1] -> whole new ports per zone.

Genes : g0 = share of the budget to spend;  g1 = threshold tau;  g2..g276 = zone weights w_z.
Decode: s_z = max(w_z - tau, 0)  (zones with w_z <= tau are switched OFF, so layouts can be sparse);
        target = floor(g0 * B);  allocate in proportion to s_z;  zones that hit their cap pass the excess to the
        other active zones (water-filling);  round to whole ports by largest remainder.
Every individual therefore has total <= B and x_z <= cap_z by construction (decoder-based constraint handling).
Batched: G is (P, 277) and the result is (P, 275).
"""
import torch

N_EXTRA = 2          # genes before the zone weights


class Decoder:
    def __init__(self, piles, budget, cap_mult=1.0, device="cpu"):
        self.dev = device
        self.piles = torch.as_tensor(piles, dtype=torch.float64, device=device)
        self.cap = torch.floor(cap_mult * self.piles)            # max new ports per zone
        self.B = int(budget)
        self.Z = len(piles)

    @property
    def n_var(self):
        return self.Z + N_EXTRA

    def decode(self, G, max_iter=60):
        G = torch.as_tensor(G, dtype=torch.float64, device=self.dev)
        if G.dim() == 1:
            G = G[None]
        tau = G[:, 1:2]
        s = torch.clamp(G[:, N_EXTRA:] - tau, min=0.0)
        target = torch.floor(G[:, 0] * self.B + 1e-9)             # (P,)
        x = torch.zeros_like(s)
        free = s > 0
        rem = target.clone()
        for _ in range(max_iter):
            sf = s * free
            den = sf.sum(1, keepdim=True)
            add = torch.where(den > 0, sf / den.clamp_min(1e-300) * rem[:, None], torch.zeros_like(s))
            x_new = torch.minimum(x + add, self.cap[None])
            rem = target - x_new.sum(1)
            free = free & (x_new < self.cap[None] - 1e-9)
            x = x_new
            if bool((rem < 1e-6).all()) or not bool(free.any()):
                break
        # largest-remainder rounding to whole ports
        xi = torch.floor(x + 1e-9)
        r = torch.floor(x.sum(1) + 1e-6) - xi.sum(1)             # extra ports to hand out
        frac = x - xi
        frac = torch.where((xi >= self.cap[None]) | (frac <= 1e-9), torch.full_like(frac, -1.0), frac)
        rank = torch.argsort(torch.argsort(-frac, dim=1), dim=1)
        give = (rank < r[:, None]) & (frac > 0)
        return xi + give.to(xi.dtype)

    def encode(self, x):
        """Layout -> genome that decodes back to it (used to seed the population with greedy layouts)."""
        x = torch.as_tensor(x, dtype=torch.float64, device=self.dev)
        if x.dim() == 1:
            x = x[None]
        tot = x.sum(1)
        g0 = torch.clamp((tot + 0.5) / self.B, max=1.0)
        w = x / x.max(1, keepdim=True).values.clamp_min(1e-12)
        g = torch.zeros(x.shape[0], self.n_var, dtype=torch.float64, device=self.dev)
        g[:, 0] = g0
        g[:, 1] = 0.0
        g[:, N_EXTRA:] = w
        return g
