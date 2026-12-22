"""MODULE 1 - data.
Input : UrbanEV CSVs (occupancy, inf, distance, weather_central, poi) + holiday calendar from config.
Output: dict with
  occ  (T, Z) DataFrame  occupied piles per zone-hour (COUNTS, checked)
  L    (D, 24, Z) array  the same as a day x hour x zone tensor
  cap  (Z,)              piles per zone
  A    (Z, Z)            1 if zones are within the spill radius (no self-loops)
  cal  (T, k) DataFrame  hour, dow, how, holiday, makeup, days_to_holiday
  wx   (T, 3) DataFrame  T (deg C), U (humidity %), nRAIN (0-3)
  zf   (Z, k) DataFrame  log_piles, area_km2, POI counts (3 categories)
  valid    (T, Z) bool   False = cell inside a stuck run (masked: neither observed nor censored)
  censored (T, Z) bool   load >= piles - delta, on valid cells only
  clean_report dict      how many cells each rule masked
  dates (D,)             day index;  split: 'train' | 'cal' | 'test' per day
"""
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


def _calendar(index, cfg):
    days = index.normalize()
    hol = pd.DatetimeIndex([d for a, b in cfg.HOLIDAYS for d in pd.date_range(a, b)])
    mk = pd.DatetimeIndex(pd.to_datetime(cfg.MAKEUP_WORKDAYS))
    gap = np.abs((days.values[:, None] - hol.values[None, :]).astype("timedelta64[D]").astype(int)).min(1)
    return pd.DataFrame({
        "hour": index.hour, "dow": index.dayofweek, "how": index.dayofweek * 24 + index.hour,
        "holiday": days.isin(hol).astype(int), "makeup": days.isin(mk).astype(int),
        "days_to_holiday": np.minimum(gap, 7),
    }, index=index)


def _bool_runs(b):
    """For a 1-D bool array: length of the run of True that each True cell belongs to (0 elsewhere)."""
    out = np.zeros(len(b), int)
    d = np.diff(np.r_[0, b.astype(int), 0])
    for a, e in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
        out[a:e] = e - a
    return out


def _identical_runs(col):
    """For a 1-D array: length of the block of identical consecutive values that each cell belongs to."""
    idx = np.flatnonzero(np.r_[True, col[1:] != col[:-1], True])
    n = np.diff(idx)
    return np.repeat(n, n)


def clean_mask(v, cap, cfg):
    """Cells to mask because they look like stuck sensors / outages. Returns (bad, report)."""
    full_h = getattr(cfg, "CLEAN_FULL_RUN_H", 24)
    ident_h = getattr(cfg, "CLEAN_IDENTICAL_RUN_H", None)
    T, Z = v.shape
    full = v >= cap
    bad_full = np.zeros((T, Z), bool)
    bad_same = np.zeros((T, Z), bool)
    if full_h:
        bad_full = np.stack([_bool_runs(full[:, j]) >= full_h for j in range(Z)], 1)
    if ident_h:
        bad_same = np.stack([_identical_runs(v[:, j]) >= ident_h for j in range(Z)], 1)
    bad = bad_full | bad_same
    tot = v.sum()
    rep = {
        "cells masked: full runs": int(bad_full.sum()), "cells masked: identical runs": int(bad_same.sum()),
        "cells masked: total": int(bad.sum()), "share of cells %": round(float(100 * bad.mean()), 2),
        "zones touched": int(bad.any(0).sum()), "share of load %": round(100 * float(v[bad].sum() / tot), 2),
    }
    return bad, rep


def _zone_features(inf, zones, poi):
    z = inf.groupby("TAZID").agg(piles=("charge_count", "sum"), area=("area", "first"),
                                 lon=("longitude", "mean"), lat=("latitude", "mean")).reindex(zones)
    # POI -> zone of the nearest station (within 2 km); equirectangular metres at Shenzhen latitude
    k = np.array([111_320 * np.cos(np.radians(22.6)), 110_540])
    tree = cKDTree(inf[["longitude", "latitude"]].values * k)
    dist, idx = tree.query(poi[["longitude", "latitude"]].values * k)
    poi = poi.assign(TAZID=inf.TAZID.values[idx])[dist <= 2000]
    counts = poi.groupby(["TAZID", "primary_types"]).size().unstack(fill_value=0).reindex(zones, fill_value=0)
    counts.columns = ["poi_" + c.split()[0] for c in counts.columns]
    return pd.concat([np.log(z.piles).rename("log_piles"), (z.area / 1e6).rename("area_km2"), counts], axis=1)


def load(cfg):
    d = cfg.DATA_DIR
    occ = pd.read_csv(d / "occupancy.csv", index_col=0, parse_dates=True)
    occ.columns = occ.columns.astype(int)
    zones = list(occ.columns)
    inf = pd.read_csv(d / "inf.csv")
    cap = inf.groupby("TAZID").charge_count.sum().reindex(zones).values.astype(float)

    # --- checks that go in the report (one sentence each) ---------------------------
    v = occ.values
    assert not np.isnan(v).any() and len(occ) % 24 == 0
    assert (v <= cap + 1e-9).all(), "occupancy must never exceed piles"
    share_int = np.isclose(v, np.round(v)).mean()
    assert share_int > 0.99, "occupancy should be counts, not percentages"

    dist = pd.read_csv(d / "distance.csv").values.astype(float)
    A = ((dist <= cfg.SPILL_RADIUS_M) & (dist > 0)).astype(float)
    w = pd.read_csv(d / "weather_central.csv")
    w.index = pd.to_datetime(w.pop("time"), format="%Y/%m/%d %H:%M")
    wx = w[["T", "U", "nRAIN"]].reindex(occ.index).interpolate(limit_direction="both")
    poi = pd.read_csv(d / "poi.csv")

    n_days = len(occ) // 24
    dates = occ.index[::24].normalize()
    split = np.where(dates < pd.Timestamp(cfg.TRAIN_END), "train",
                     np.where(dates < pd.Timestamp(cfg.CAL_END), "cal", "test"))
    big = cap >= 20 if cfg.CENSOR_DELTA > 0 else np.ones_like(cap, bool)
    bad, clean_report = clean_mask(v, cap, cfg)
    valid = ~bad
    censored = (v >= cap - cfg.CENSOR_DELTA * big) & valid
    return dict(
        occ=occ, L=v.reshape(n_days, 24, -1), cap=cap, zones=zones, dist=dist, A=A,
        cal=_calendar(occ.index, cfg), wx=wx, zf=_zone_features(inf, zones, poi),
        censored=censored, valid=valid, clean_report=clean_report, dates=dates, split=split, share_int=share_int,
    )


def summary(d):
    """Numbers for the report's data section."""
    v, cap, c = d["occ"].values, d["cap"], d["censored"]
    return {
        "days x hours x zones": d["L"].shape,
        "piles": int(cap.sum()),
        "share of values that are whole numbers": round(float(d["share_int"]), 4),
        "mean utilisation": round(float((v / cap).mean()), 3),
        "masked as stuck (cells %, zones)": (float(d["clean_report"]["share of cells %"]), int(d["clean_report"]["zones touched"])),
        "censored cells % (after cleaning)": round(100 * float(c.mean()), 2),
        "load in censored cells %": round(100 * float(v[c].sum() / v.sum()), 2),
        "zones ever censored": int(c.any(0).sum()),
        "zones censored in >= 5% of valid hours": int((c.sum(0) / np.maximum(d["valid"].sum(0), 1) >= 0.05).sum()),
        "half-integer cells": int((~np.isclose(v, np.round(v))).sum()),
        "neighbours within radius (mean)": round(float(d["A"].sum(1).mean()), 1),
        "zones with no neighbour": int((d["A"].sum(1) == 0).sum()),
        "days per split": {k: int(v) for k, v in pd.Series(d["split"]).value_counts().items()},
        "holiday days": int(d["cal"]["holiday"].sum() // 24),
    }
