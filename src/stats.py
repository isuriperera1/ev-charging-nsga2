"""Statistics for comparing independent runs of stochastic algorithms (E4): Mann-Whitney U, Vargha-Delaney A12, Holm."""
import numpy as np
from scipy.stats import mannwhitneyu


def a12(x, y):
    """P(X > Y) + 0.5 P(X = Y): the chance a run of x beats a run of y. 0.5 = no difference; 0.56 small, 0.64 medium, 0.71 large."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    gt = (x[:, None] > y[None, :]).sum()
    eq = (x[:, None] == y[None, :]).sum()
    return float((gt + 0.5 * eq) / (len(x) * len(y)))


def mwu(x, y):
    """Two-sided Mann-Whitney U p-value (exact/asymptotic chosen by scipy) and A12 of x over y."""
    try:
        p = float(mannwhitneyu(x, y, alternative="two-sided").pvalue)
    except ValueError:
        p = 1.0
    if np.isnan(p):                                      # every value identical: no evidence of a difference
        p = 1.0
    return p, a12(x, y)


def holm(pvals):
    """Holm step-down adjusted p-values, returned in the input order."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def magnitude(a):
    d = abs(a - 0.5)
    return "negligible" if d < 0.06 else "small" if d < 0.14 else "medium" if d < 0.21 else "large"
