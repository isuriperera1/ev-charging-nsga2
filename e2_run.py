"""E2: ML validation.
 (a) Synthetic censoring: hide demand on purpose at a realistic rate (real: 0.44% of training cells) and at heavy rates,
     several seeds; naive regression vs AFT, scored against the TRUE values on the held-out hidden cells.
 (b) Real held-out accuracy (piles) of seasonal / naive / AFT, with and without the Spring Festival week."""
import sys, time, pathlib, argparse
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import config as cfg
from src import data, ml

p = argparse.ArgumentParser(); p.add_argument("--device", default="cuda"); p.add_argument("--seeds", type=int, default=5)
p.add_argument("--factors", default="0.9,0.85,0.7,0.5,0.35")
a = p.parse_args()
d = data.load(cfg); c = ml._cells(d); sp = ml.split_rows(d)
T0 = time.time()
print(f"real censoring: {100*c['cens'][sp['train'] & c['valid']].mean():.2f}% of valid training cells")

print(f"\n(a) Synthetic censoring, {a.seeds} seeds, held-out hidden cells; mean (sd) over seeds")
print(f"{'cap factor':>10s} {'hidden %':>8s} | {'AFT recovered %':>17s} {'naive recovered %':>19s} | {'AFT bias':>14s} {'naive bias':>14s} | {'AFT MAE':>13s} {'naive MAE':>13s} (piles, hidden cells)")
for f in [float(x) for x in a.factors.split(",")]:
    R = [ml.synthetic_censor(d, lambda uo, rows: ml.make_features(d, uo, rows), cfg, f, a.device, seed=s) for s in range(a.seeds)]
    g = lambda m, k: np.array([r[m][k] for r in R])
    ms = lambda v: f"{v.mean():6.1f} ({v.std():4.1f})"
    print(f"{f:10.2f} {R[0]['share of train cells hidden %']:8.2f} | {ms(g('AFT','hidden demand recovered %')):>17s} {ms(g('naive','hidden demand recovered %')):>19s} | "
          f"{ms(g('AFT','bias hidden (piles)')):>14s} {ms(g('naive','bias hidden (piles)')):>14s} | {ms(g('AFT','MAE hidden (piles)')):>13s} {ms(g('naive','MAE hidden (piles)')):>13s}", flush=True)

print("\n(b) Real held-out accuracy (piles per zone-hour), valid cells only; Spring Festival week = last HOLIDAYS entry (2023 dates verified, see config)")
fit, val = sp["train"] & c["valid"], sp["cal"] & c["valid"]
X, _ = ml.make_features(d, c["u"], fit)
capr = d["cap"][c["zi"]]
day = c["ti"] // 24
a_, b_ = cfg.HOLIDAYS[-1]
sf = sp["test"] & (d["dates"][day] >= a_) & (d["dates"][day] <= b_)
rest = sp["test"] & ~sf
print(f"{'model':10s} " + " ".join(f"{n:>22s}" for n in ("all held-out", "Spring Festival week", "other days")))
res = {}
for seed in range(a.seeds):
    aft, _ = ml.fit_aft(X, c["u"], c["cens"], fit, cfg, val, a.device, seed=seed)
    nv = ml.fit_naive(X, c["u"], fit, cfg, val, a.device, seed=seed)
    preds = {"seasonal": ml.seasonal_u(d, c["u"], fit), "naive XGB": ml.predict_u(nv, X, cfg, False), "AFT XGB": ml.predict_u(aft, X, cfg)}
    for k, pu in preds.items():
        res.setdefault(k, []).append([ml.score(pu, c["u"], c["cens"], c["valid"], capr, rows)["MAE"] for rows in (sp["test"], sf, rest)])
for k, v in res.items():
    v = np.array(v)
    print(f"{k:10s} " + " ".join(f"{v[:, i].mean():14.3f} (sd {v[:, i].std():.3f})" for i in range(3)))
print(f"\ntotal {time.time()-T0:.0f}s")
