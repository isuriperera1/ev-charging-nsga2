"""MODULE 8 helpers - choosing layouts from a Pareto front without looking at the held-out data."""
import numpy as np


def pick_by_spend(unmet, ports, limits):
    """For each port limit: index of the layout that uses <= limit ports and has the lowest unmet load (ties: fewer ports).
    None if no layout fits. `unmet` must come from the OPTIMISATION scenarios, never from the held-out ones."""
    unmet, ports = np.asarray(unmet, float), np.asarray(ports, float)
    out = []
    for lim in limits:
        ok = np.flatnonzero(ports <= lim + 1e-9)
        out.append(None if len(ok) == 0 else int(ok[np.lexsort((ports[ok], unmet[ok]))[0]]))
    return out


def knee(F):
    """Index of the front member closest to the ideal point after min-max normalising each objective (rows = layouts)."""
    F = np.asarray(F, float)
    span = np.where(F.max(0) - F.min(0) > 0, F.max(0) - F.min(0), 1.0)
    return int(np.argmin((((F - F.min(0)) / span) ** 2).sum(1)))
