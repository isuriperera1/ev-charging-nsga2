"""Scenario run: fit the demand model, build scenarios, and CHECK them against the held-out months (no optimiser)."""
import sys, time, pathlib, argparse
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np, torch
import config as cfg
from src import data, ml, scenarios as sc
from src.simulator import prepare, objectives

p = argparse.ArgumentParser(); p.add_argument("--device", default="cuda"); p.add_argument("--S", type=int, default=500)
a = p.parse_args()
dev = "cuda" if torch.cuda.is_available() and a.device == "cuda" else "cpu"
d = data.load(cfg); c = ml._cells(d); sp = ml.split_rows(d)
fit = sp["train"] & c["valid"]; val = sp["cal"] & c["valid"]
X, _ = ml.make_features(d, c["u"], fit)
aft, sg = ml.fit_aft(X, c["u"], c["cens"], fit, cfg, val, a.device)
nv = ml.fit_naive(X, c["u"], fit, cfg, val, a.device)
preds = {"AFT": ml.predict_u(aft, X, cfg), "naive": ml.predict_u(nv, X, cfg, False), "seasonal": ml.seasonal_u(d, c["u"], fit)}
cal_days, test_days = sc.days_of(d, "cal"), sc.days_of(d, "test")
tgt = d["L"][test_days]                                                  # what was actually observed Jan-Feb
Lt, ct, At = prepare(tgt, d["cap"], d["A"], dev)
f_real = objectives(torch.zeros(1, len(d["cap"]), dtype=torch.float64, device=dev), Lt, ct, At, cfg)[0].cpu().numpy()
print(f"observed held-out days ({len(test_days)}): mean daily load {tgt.sum((1,2)).mean():.0f} pile-h, "
      f"std {tgt.sum((1,2)).std():.0f}; no-new-ports unmet {f_real[0]:.1f} port-h/day, CVaR {f_real[1]:.1f}")

print("\nCheck: scenarios at growth 1.0, conditions from the held-out days; residual pool = December only vs September-December")
pools = {"Dec only": cal_days, "Sep-Dec": sc.days_of(d, "train", "cal")}
for name, pu in preds.items():
    res = sc.log_residuals(pu, c["u"], c["valid"], cfg.ML_SHIFT)
    for pname, pool in pools.items():
        L, info = sc.generate(d, pu, res, a.S, 1, test_days, pool, {1.0: 1.0}, cfg.ML_SHIFT)
        day = L.sum((1, 2))
        Ls, cs, As = prepare(L, d["cap"], d["A"], dev)
        f = objectives(torch.zeros(1, len(d["cap"]), dtype=torch.float64, device=dev), Ls, cs, As, cfg)[0].cpu().numpy()
        print(f"{name:8s} {pname:8s} daily load {day.mean():7.0f} = {100*day.mean()/tgt.sum((1,2)).mean():5.1f}% of observed, std {day.std():6.0f} "
              f"(observed {tgt.sum((1,2)).std():.0f}); unmet {f[0]:6.1f}, CVaR {f[1]:7.1f}; zone-hours above piles {100*float((L > d['cap'][None,None,:]).mean()):.2f}%")
print(f"(observed: {100*float((tgt >= d['cap'][None,None,:]).mean()):.2f}% of zone-hours are full; unmet is 0 by construction because observed load is capped at the piles)")

print("\nNo-new-ports shortage under each growth case (AFT scenarios, conditions and residuals from September-December):")
pu = preds["AFT"]; res = sc.log_residuals(pu, c["u"], c["valid"], cfg.ML_SHIFT)
for g in sorted(cfg.GROWTH_CASES):
    L, _ = sc.generate(d, pu, res, a.S, 2, sc.days_of(d, "train", "cal"), sc.days_of(d, "train", "cal"), {g: 1.0}, cfg.ML_SHIFT)
    Ls, cs, As = prepare(L, d["cap"], d["A"], dev)
    f = objectives(torch.zeros(1, len(d["cap"]), dtype=torch.float64, device=dev), Ls, cs, As, cfg)[0].cpu().numpy()
    print(f"growth x{g}: unmet {f[0]:.1f} port-h/day ({100*f[0]/L.sum((1,2)).mean():.2f}% of demand), CVaR {f[1]:.1f}")
