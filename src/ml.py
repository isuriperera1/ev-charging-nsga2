"""MODULE 2 - machine learning: how much demand would there have been if capacity had not capped it?

Every observed value is "occupied piles", which can never exceed the piles. When a zone is full the true demand is
only known to be AT LEAST that (right-censored). XGBoost's survival:aft objective handles this: uncensored cells are
exact labels, censored cells are lower bounds. Target is u = occupied / piles (+ ML_SHIFT, because AFT needs > 0).

Models compared:  seasonal (zone x hour-of-week mean) | naive XGBoost (treats full cells as exact) | AFT XGBoost.
Cells flagged invalid by the cleaning rule (stuck readings) are never used for training or scoring.
Also here: synthetic_censor(): hide demand on purpose and check the model recovers it (the test that justifies AFT).
"""
import numpy as np
import pandas as pd
import xgboost as xgb

BASE_COLS = ["hour", "dow", "holiday", "makeup", "days_to_holiday", "T", "U", "nRAIN"]


def _cells(d):
    """Row-aligned (T*Z) arrays in time-major order: u, censored, valid, zone index, time index."""
    occ = d["occ"]
    T, Z = occ.shape
    return dict(
        u=(occ.values / d["cap"][None, :]).ravel(),
        cens=d["censored"].ravel(), valid=d["valid"].ravel(),
        zi=np.tile(np.arange(Z), T), ti=np.repeat(np.arange(T), Z), T=T, Z=Z,
    )


def make_features(d, u, fit_rows):
    """Feature matrix (T*Z, k). Zone profile features come from the rows in `fit_rows` only (no future information).
    `u` is the observed fraction used for the profiles (censored values included, exactly as observed)."""
    c = _cells(d)
    zi, ti, Z = c["zi"], c["ti"], c["Z"]
    cal, wx, zf = d["cal"], d["wx"], d["zf"]
    t_feat = pd.concat([cal[["hour", "dow", "holiday", "makeup", "days_to_holiday"]], wx[["T", "U", "nRAIN"]]], axis=1)
    X = t_feat.values[ti].astype("float32")
    z = zf.values[zi].astype("float32")
    hour, how = cal["hour"].values[ti], cal["how"].values[ti]
    df = pd.DataFrame({"zi": zi, "hod": hour, "how": how, "u": u})[fit_rows]
    prof_z = df.groupby("zi").u.mean().reindex(range(Z)).fillna(df.u.mean())
    prof_zh = df.groupby(["zi", "hod"]).u.mean()
    prof_zw = df.groupby(["zi", "how"]).u.mean()
    zh = prof_zh.reindex(pd.MultiIndex.from_arrays([zi, hour])).values
    zw = prof_zw.reindex(pd.MultiIndex.from_arrays([zi, how])).values
    zh = np.where(np.isnan(zh), prof_z.values[zi], zh)
    zw = np.where(np.isnan(zw), zh, zw)
    prof = np.c_[prof_z.values[zi], zh, zw].astype("float32")
    names = BASE_COLS + list(zf.columns) + ["zone_u", "zone_hod_u", "zone_how_u"]
    return np.c_[X, z, prof], names


def split_rows(d):
    ti = np.repeat(np.arange(d["occ"].shape[0]), d["occ"].shape[1])
    day = ti // 24
    sp = np.asarray(d["split"])[day]
    return {k: sp == k for k in ("train", "cal", "test")}


def fit_aft(X, u, cens, rows, cfg, val_rows, device="cpu", scale=None, seed=0):
    """Interval-censored survival model. Uncensored: lower = upper = u + shift. Censored: lower = u + shift, upper = inf.
    Stops early on `val_rows` (calibration month, with its own censoring flags). scale=None picks sigma from cfg.ML_SCALES
    by the validation likelihood (a proper likelihood, so values are comparable across sigma). Returns (model, sigma)."""
    def dm(r):
        y = u[r] + cfg.ML_SHIFT
        hi = y.copy(); hi[cens[r]] = np.inf
        return xgb.DMatrix(X[r], label_lower_bound=y, label_upper_bound=hi)
    dtr, dva = dm(rows), dm(val_rows)
    best = None
    for sg in ([scale] if scale else cfg.ML_SCALES):
        p = dict(objective="survival:aft", eval_metric="aft-nloglik", tree_method="hist", device=device, seed=seed,
                 aft_loss_distribution="normal", aft_loss_distribution_scale=sg, **cfg.ML_PARAMS)
        mdl = xgb.train(p, dtr, cfg.ML_ROUNDS, evals=[(dva, "val")], early_stopping_rounds=cfg.ML_EARLY_STOP,
                        verbose_eval=False)
        if best is None or mdl.best_score < best[0]:
            best = (mdl.best_score, mdl, sg)
    return best[1], best[2]


def fit_naive(X, u, rows, cfg, val_rows, device="cpu", seed=0):
    """Same features, ordinary regression on the observed values (ignores that full cells are capped)."""
    p = dict(objective="reg:squarederror", tree_method="hist", device=device, seed=seed, **cfg.ML_PARAMS)
    return xgb.train(p, xgb.DMatrix(X[rows], label=u[rows]), cfg.ML_ROUNDS,
                     evals=[(xgb.DMatrix(X[val_rows], label=u[val_rows]), "val")],
                     early_stopping_rounds=cfg.ML_EARLY_STOP, verbose_eval=False)


def predict_u(model, X, cfg, aft=True):
    """Predicted demand as a fraction of piles (median for AFT). Uses the best iteration found by early stopping."""
    p = model.predict(xgb.DMatrix(X), iteration_range=(0, model.best_iteration + 1))
    return p - cfg.ML_SHIFT if aft else p


def seasonal_u(d, u, fit_rows):
    """Baseline: mean fraction per zone x hour-of-week over the fitting rows (observed values, censoring ignored)."""
    c = _cells(d)
    how = d["cal"]["how"].values[c["ti"]]
    df = pd.DataFrame({"zi": c["zi"], "how": how, "u": u})[fit_rows]
    m = df.groupby(["zi", "how"]).u.mean().reindex(pd.MultiIndex.from_arrays([c["zi"], how])).values
    return np.where(np.isnan(m), np.nanmean(m), m)


def score(pred_u, u, cens, valid, cap_row, rows):
    """Errors in PILES on valid cells of `rows`; also on full (censored) cells, where truth is only a lower bound."""
    m = rows & valid
    e = (pred_u[m] - u[m]) * cap_row[m]
    out = {"MAE": float(np.abs(e).mean()), "RMSE": float(np.sqrt((e ** 2).mean())), "bias": float(e.mean())}
    mc = m & cens
    if mc.any():
        out["share of full cells predicted >= piles"] = float((pred_u[mc] >= u[mc] - 1e-9).mean())
    return out


def synthetic_censor(d, X_fn, cfg, factor=0.5, device="cpu", seed=0):
    """Hide demand on purpose: pretend every zone only had `factor` x its piles, so any cell with u >= factor is
    observed as `factor` and flagged censored. Train naive and AFT on that, then compare with the TRUE values on the
    hidden cells of the held-out days. X_fn(u_obs, fit_rows) must build features from the censored data.
    The true values never exceed the real piles, so predictions are clipped at 1.0 (x piles) before comparing;
    the model's claims above the real capacity cannot be checked with this test."""
    c = _cells(d)
    sp = split_rows(d)
    ok = c["valid"] & ~c["cens"]                                   # cells whose true value we trust
    u_true = c["u"]
    cens2 = (u_true >= factor) & ok
    u_obs = np.where(cens2, factor, u_true)
    tr, va = sp["train"] & ok, sp["cal"] & ok
    X, _ = X_fn(u_obs, tr)
    aft, sg = fit_aft(X, u_obs, cens2, tr, cfg, va, device, seed=seed)
    nv = fit_naive(X, u_obs, tr, cfg, va, device, seed=seed)
    ev = sp["test"] & ok
    hid = ev & (u_true >= factor)
    capr = d["cap"][c["zi"]]
    out = {"share of train cells hidden %": round(100 * float(cens2[tr].mean()), 2), "n hidden test cells": int(hid.sum()),
           "AFT sigma chosen": sg}
    for name, pr in (("AFT", predict_u(aft, X, cfg, True)), ("naive", predict_u(nv, X, cfg, False))):
        pr = np.clip(pr, 0, 1.0)
        eh = (pr[hid] - u_true[hid]) * capr[hid]
        ea = (pr[ev] - u_true[ev]) * capr[ev]
        out[name] = {"MAE hidden (piles)": round(float(np.abs(eh).mean()), 2),
                     "bias hidden (piles)": round(float(eh.mean()), 2),
                     "hidden demand recovered %": round(100 * float((pr[hid] * capr[hid]).sum() / (u_true[hid] * capr[hid]).sum()), 1),
                     "MAE all test cells (piles)": round(float(np.abs(ea).mean()), 2)}
    return out
