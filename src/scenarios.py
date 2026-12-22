"""MODULE 3 - scenarios: what could a day look like, with demand that capacity did not hide?

One scenario = (conditions day) x (residual day) x (growth case):
  conditions day : a real day's calendar + weather -> the ML model's predicted median demand for every zone-hour
  residual day   : a real day from the calibration month -> its log-residuals (actual vs predicted) for every zone-hour.
                   The residuals of one day are kept together, so zones that were busy together stay busy together.
  growth case    : demand multiplier g drawn with probability GROWTH_CASES[g]
  load = ((pred + shift) * exp(residual) - shift), floored at 0, x piles x g      -> piles of demand (can exceed piles)
Residuals of full (censored) cells are lower bounds (kept as observed); cells flagged invalid get residual 0.
Output: load tensor (S, 24, Z) + the index of the conditions day, residual day and growth of each scenario.
"""
import numpy as np


def log_residuals(pred_u, u, valid, shift):
    """log((u + shift) / (pred + shift)) per cell; 0 for invalid cells."""
    r = np.log((u + shift) / np.clip(pred_u + shift, 1e-6, None))
    return np.where(valid, r, 0.0)


def generate(d, pred_u, resid, S, seed, cond_days, res_days, growth, shift):
    """pred_u, resid: flat (T*Z) arrays (time-major). cond_days / res_days: arrays of day indices.
    growth: {multiplier: probability}. Returns (L (S, 24, Z), info dict)."""
    D, _, Z = d["L"].shape
    P, R = pred_u.reshape(D, 24, Z), resid.reshape(D, 24, Z)
    r = np.random.default_rng(seed)
    ci, ri = r.choice(cond_days, S), r.choice(res_days, S)
    g = r.choice(list(growth), S, p=np.array(list(growth.values())) / sum(growth.values()))
    L = np.clip((P[ci] + shift) * np.exp(R[ri]) - shift, 0, None) * d["cap"][None, None, :] * g[:, None, None]
    return L, dict(cond=ci, res=ri, growth=g)


def days_of(d, *splits):
    return np.flatnonzero(np.isin(d["split"], splits))


def dev_load(d, S, growth, seed, splits=("train", "cal")):
    """Old development stand-in: real days x one growth factor (kept for quick checks)."""
    r = np.random.default_rng(seed)
    days = d["L"][np.isin(d["split"], splits)]
    return days[r.integers(0, len(days), S)] * growth


def model_free(d, S, seed, days, growth):
    """Scenarios with NO ML: real observed days (indices `days`) x a growth multiplier drawn from {multiplier: probability}.
    Observed load is capped by the piles (it is a lower bound of true demand), so this is a model-free LOWER bound."""
    r = np.random.default_rng(seed)
    ci = r.choice(days, S)
    g = r.choice(list(growth), S, p=np.array(list(growth.values())) / sum(growth.values()))
    return d["L"][ci] * g[:, None, None]
