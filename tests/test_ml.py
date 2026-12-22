"""E1: ML tests on a small synthetic world where the true (uncapped) demand is known. CPU, a few seconds."""
import sys, pathlib, types
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
import config as _cfg
from src import ml

cfg = types.SimpleNamespace(**{k: getattr(_cfg, k) for k in dir(_cfg) if k.isupper()})
cfg.ML_SCALES = (0.2, 0.3, 0.4)


def world(Z=12, D=70, seed=0, level=0.8):
    """Latent fraction u = zone level x daily shape x lognormal noise (sigma 0.25); observed = min(u, 1)."""
    r = np.random.default_rng(seed)
    idx = pd.date_range("2022-09-01", periods=D * 24, freq="h")
    hour = idx.hour.values
    shape = 0.6 + 0.8 * np.exp(-0.5 * ((hour - 18) / 3.0) ** 2)
    base = level * r.uniform(0.5, 1.2, Z)
    lat = base[None, :] * shape[:, None] * np.exp(0.25 * r.standard_normal((len(idx), Z)))
    cap = r.integers(6, 40, Z).astype(float)
    cens = lat >= 1.0
    occ = pd.DataFrame(np.minimum(lat, 1.0) * cap, index=idx)
    cal = pd.DataFrame({"hour": hour, "dow": idx.dayofweek, "how": idx.dayofweek * 24 + hour, "holiday": 0,
                        "makeup": 0, "days_to_holiday": 7}, index=idx)
    wx = pd.DataFrame({"T": 25.0, "U": 60.0, "nRAIN": 0.0}, index=idx)
    zf = pd.DataFrame({"log_piles": np.log(cap), "area_km2": 1.0})
    split = np.array(["train"] * 35 + ["cal"] * 10 + ["test"] * 25)[:D]
    d = dict(occ=occ, cap=cap, censored=cens, valid=np.ones_like(cens, bool), cal=cal, wx=wx, zf=zf, split=split)
    return d, lat


def test_features_use_only_fit_rows():
    d, lat = world()
    c = ml._cells(d); sp = ml.split_rows(d)
    X1, names = ml.make_features(d, c["u"], sp["train"])
    u2 = c["u"].copy(); u2[~sp["train"]] += 5.0                  # change everything outside the fitting rows
    X2, _ = ml.make_features(d, u2, sp["train"])
    assert np.array_equal(X1, X2) and X1.shape == (len(c["u"]), len(names))


def test_rows_outside_fit_do_not_change_the_model():
    d, _ = world(Z=8, D=60)
    c = ml._cells(d); sp = ml.split_rows(d)
    X, _ = ml.make_features(d, c["u"], sp["train"])
    a, _ = ml.fit_aft(X, c["u"], c["cens"], sp["train"], cfg, sp["cal"], scale=0.3)
    u2 = c["u"].copy(); u2[sp["test"]] = 99.0                     # garbage in cells that are not used for fitting
    b, _ = ml.fit_aft(X, u2, c["cens"], sp["train"], cfg, sp["cal"], scale=0.3)
    assert np.allclose(ml.predict_u(a, X, cfg), ml.predict_u(b, X, cfg))


def test_aft_recovers_hidden_demand_better_than_naive():
    d, lat = world(level=1.0)                                     # roughly 40% of cells are full
    c = ml._cells(d); sp = ml.split_rows(d)
    assert 0.2 < c["cens"][sp["train"]].mean() < 0.7
    X, _ = ml.make_features(d, c["u"], sp["train"])
    aft, sg = ml.fit_aft(X, c["u"], c["cens"], sp["train"], cfg, sp["cal"])
    nv = ml.fit_naive(X, c["u"], sp["train"], cfg, sp["cal"])
    pa, pn = ml.predict_u(aft, X, cfg), ml.predict_u(nv, X, cfg, aft=False)
    m = sp["test"] & c["cens"]                                    # the full cells, where the truth is hidden
    truth = lat.ravel()
    err_a, err_n = abs(pa[m].mean() - truth[m].mean()), abs(pn[m].mean() - truth[m].mean())
    assert err_a < 0.85 * err_n, (err_a, err_n)                   # AFT misses less of the hidden demand
    allm = sp["test"]                                             # and the total latent demand is closer overall
    assert abs(pa[allm].mean() - truth[allm].mean()) < abs(pn[allm].mean() - truth[allm].mean())
    assert pa[m].mean() > pn[m].mean() and pn[m].mean() < 1.0 <= truth[m].min() + 1e-9
    assert sg in cfg.ML_SCALES


def test_with_no_censoring_aft_and_naive_agree_roughly():
    d, _ = world(level=0.3)                                       # almost nothing is full
    c = ml._cells(d); sp = ml.split_rows(d)
    assert c["cens"].mean() < 0.01
    X, _ = ml.make_features(d, c["u"], sp["train"])
    aft, _ = ml.fit_aft(X, c["u"], c["cens"], sp["train"], cfg, sp["cal"])
    nv = ml.fit_naive(X, c["u"], sp["train"], cfg, sp["cal"])
    capr = d["cap"][c["zi"]]
    ma = ml.score(ml.predict_u(aft, X, cfg), c["u"], c["cens"], c["valid"], capr, sp["test"])["MAE"]
    mn = ml.score(ml.predict_u(nv, X, cfg, aft=False), c["u"], c["cens"], c["valid"], capr, sp["test"])["MAE"]
    assert ma < 1.5 * mn + 0.2


def test_seasonal_baseline_is_the_cell_mean():
    d, _ = world(Z=5, D=70)
    c = ml._cells(d); sp = ml.split_rows(d)
    s = ml.seasonal_u(d, c["u"], sp["train"])
    how = d["cal"]["how"].values[c["ti"]]
    i = np.flatnonzero(sp["test"])[0]
    sel = sp["train"] & (c["zi"] == c["zi"][i]) & (how == how[i])
    assert np.isclose(s[i], c["u"][sel].mean())


def test_synthetic_censor_runs_and_aft_not_worse_on_bias():
    d, _ = world(level=0.8, D=80)
    d["split"] = np.array(["train"] * 40 + ["cal"] * 10 + ["test"] * 30)
    out = ml.synthetic_censor(d, lambda uo, rows: ml.make_features(d, uo, rows), cfg, factor=0.5)
    assert out["n hidden test cells"] > 100
    assert abs(out["AFT"]["bias hidden (piles)"]) <= abs(out["naive"]["bias hidden (piles)"]) + 1e-9
    assert out["AFT"]["hidden demand recovered %"] > out["naive"]["hidden demand recovered %"]


def test_seed_controls_the_randomness_of_the_fit():
    d, _ = world(Z=8, D=60)
    c = ml._cells(d); sp = ml.split_rows(d)
    X, _ = ml.make_features(d, c["u"], sp["train"])
    f = lambda s: ml.predict_u(ml.fit_aft(X, c["u"], c["cens"], sp["train"], cfg, sp["cal"], scale=0.3, seed=s)[0], X, cfg)
    assert np.allclose(f(1), f(1)) and not np.allclose(f(1), f(2))
