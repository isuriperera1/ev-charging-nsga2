"""ML run: real data -> features -> seasonal / naive / AFT on calibration + held-out -> synthetic censoring test."""
import sys, time, pathlib, argparse
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import config as cfg
from src import data, ml

p = argparse.ArgumentParser(); p.add_argument("--device", default="cuda"); a = p.parse_args()
d = data.load(cfg); c = ml._cells(d); sp = ml.split_rows(d)
fit = sp["train"] & c["valid"]; val = sp["cal"] & c["valid"]
capr = d["cap"][c["zi"]]
X, names = ml.make_features(d, c["u"], fit)
print(f"rows {len(X):,}, features {len(names)}: {names}\ntrain rows used {fit.sum():,}, censored among them {(c['cens'] & fit).sum():,}")

t = time.time(); aft, sg = ml.fit_aft(X, c["u"], c["cens"], fit, cfg, val, a.device); print(f"AFT fit {time.time()-t:.1f}s, sigma {sg}, stopped at round {aft.best_iteration+1}")
t = time.time(); nv = ml.fit_naive(X, c["u"], fit, cfg, val, a.device); print(f"naive fit {time.time()-t:.1f}s, stopped at round {nv.best_iteration+1}")
pred = {"seasonal": ml.seasonal_u(d, c["u"], fit), "naive XGB": ml.predict_u(nv, X, cfg, False),
        "AFT XGB": ml.predict_u(aft, X, cfg, True)}
for part in ("train", "cal", "test"):
    print(f"\n--- {part} ({(sp[part] & c['valid']).sum():,} valid cells) ---")
    for k, v in pred.items():
        print(f"{k:10s}", {m: round(x, 3) for m, x in ml.score(v, c["u"], c["cens"], c["valid"], capr, sp[part]).items()})
for f in (0.7, 0.5, 0.35):
    t = time.time(); r = ml.synthetic_censor(d, lambda uo, rows: ml.make_features(d, uo, rows), cfg, f, a.device)
    print(f"\nsynthetic censoring at {f} x piles ({time.time()-t:.0f}s):", r)
