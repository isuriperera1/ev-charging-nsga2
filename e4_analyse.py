"""E4 analysis: read all e4*.jsonl, summarise hypervolume per method, compare with Mann-Whitney U + A12 + Holm."""
import sys, json, glob, pathlib, itertools
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import config as cfg
from src import stats

rows = [json.loads(l) for f in sorted(glob.glob(str(pathlib.Path(cfg.OUT_DIR) / "e4*.jsonl"))) for l in open(f)]
by = {}
for r in rows:
    by.setdefault(r["method"], {})[r["seed"]] = r
names = [m for m in ("seeded", "unseeded", "random") if m in by]
print("runs per method:", {m: len(by[m]) for m in by})
print("\nHypervolume on the FINAL (held-out) scenarios, higher is better")
print(f"{'method':10s} {'n':>3s} {'median':>8s} {'IQR':>16s} {'min':>8s} {'max':>8s} | best unmet (median) | secs/run")
for m in names:
    h = np.array([r["hv_final"] for r in by[m].values()])
    u = np.array([r["best_unmet_final"] for r in by[m].values()])
    s = np.array([r["secs"] for r in by[m].values()])
    q1, q3 = np.percentile(h, [25, 75])
    print(f"{m:10s} {len(h):3d} {np.median(h):8.4f} [{q1:.4f},{q3:.4f}] {h.min():8.4f} {h.max():8.4f} | {np.median(u):8.1f} | {s.mean():5.0f}")
print("\nSingle-layout or fixed baselines (no randomness): HV on the final scenarios")
for m in ("greedy", "proportional", "none"):
    if m in by:
        r = by[m][0]; print(f"{m:12s} HV {r['hv_final']:.4f}, best unmet {r['best_unmet_final']:.1f}")
ref = [by[m] for m in ("greedy",) if m in by]
print("\nPairwise Mann-Whitney U (two-sided), A12 = chance the FIRST method gets the higher HV; Holm over the pairs")
pairs, ps, a12s = [], [], []
for x, y in itertools.combinations(names, 2):
    p, a = stats.mwu([r["hv_final"] for r in by[x].values()], [r["hv_final"] for r in by[y].values()])
    pairs.append((x, y)); ps.append(p); a12s.append(a)
adj = stats.holm(ps) if ps else []
for (x, y), p, ph, a in zip(pairs, ps, adj, a12s):
    print(f"{x:8s} vs {y:8s}: p {p:.2e}, Holm p {ph:.2e}, A12 {a:.2f} ({stats.magnitude(a)})")
if "greedy" in by and "seeded" in by:
    g = by["greedy"][0]["hv_final"]; h = np.array([r["hv_final"] for r in by["seeded"].values()])
    print(f"\nseeded NSGA-II vs the greedy layouts alone (HV {g:.4f}): better in {int((h > g).sum())} of {len(h)} runs")
print("\nConvergence (median HV on the optimisation scenarios at the first / middle / last logged point):")
for m in ("seeded", "unseeded"):
    if m in by:
        logs = [r["hv_log"] for r in by[m].values() if r["hv_log"]]
        if logs:
            k = min(len(l) for l in logs); arr = np.array([[h for _, h in l[:k]] for l in logs])
            print(f"{m:9s} evals {logs[0][0][0]} -> {logs[0][k-1][0]}: ", [round(float(np.median(arr[:, i])), 4) for i in (0, k // 2, k - 1)])
