# ===== Visual 1: watch the simulator handle one busy day, with and without the new ports (about 30-40 s) =====
import os, sys, warnings, numpy as np, pandas as pd, matplotlib.pyplot as plt
warnings.filterwarnings("ignore", "All-NaN")
from matplotlib import animation
from matplotlib.lines import Line2D
ROOT = os.environ.get("CW_ROOT", "/kaggle/working/demo")
sys.path.insert(0, ROOT); os.chdir(ROOT)
import config as cfg
from src import data
d = data.load(cfg)
import torch
from src import simulator
_A, _cap = torch.tensor(d["A"], dtype=torch.float64), torch.tensor(d["cap"], dtype=torch.float64)
def SIM_DAILY(X, L):            # your real simulator (module 4): daily unmet port-hours per layout and day
    return simulator.simulate(torch.tensor(X), torch.tensor(L), _cap, _A, cfg.SPILL_SHARE, cfg.SPILL_ROUNDS).numpy()
def SIM_DETAIL(X, L):           # same simulator, hour-by-hour detail for one day
    _, det = simulator.simulate(torch.tensor(X), torch.tensor(L), _cap, _A, cfg.SPILL_SHARE, cfg.SPILL_ROUNDS, detail=True)
    return tuple(det[k][:, 0].numpy() for k in ("served", "left", "absorbed_in"))
zones, cap = d["zones"], d["cap"]
# the plan: chosen layout from the last run_all (full run if there is one, otherwise the quick demo)
res = cfg.OUT_DIR
run = next((res / p for p in ("run_all_full", "run_all_quick") if (res / p / "chosen_layout.csv").exists()), None)
assert run is not None, "run run_all.py first"
plan = pd.read_csv(run / "chosen_layout.csv").set_index("zone")["added"].reindex(zones).fillna(0).values.astype(float)
xy = pd.read_csv(cfg.DATA_DIR / "inf.csv").groupby("TAZID")[["longitude", "latitude"]].mean().reindex(zones).values
GROWTH = 1.75                                       # the high growth case, where expansion matters most
test = np.flatnonzero(np.asarray(d["split"]) == "test")
L = d["L"][test].astype(float)                       # real Jan-Feb days (the model-free test set)
ok = d["valid"].reshape(d["L"].shape)[test]          # stuck sensor readings are replaced by that zone-hour's median
med = np.nanmedian(np.where(ok, L, np.nan), axis=0)
L = np.where(ok, L, np.nan_to_num(med)[None]) * GROWTH
X = np.stack([np.zeros_like(plan), plan])            # layout 0 = no new ports, layout 1 = the plan
U = SIM_DAILY(X, L)                                  # (2, days) daily unmet port-hours
k = int(np.argmax(U[0]))                             # the busiest day with no new ports
day = pd.Timestamp(d["dates"][test[k]]).strftime("%a %d %b %Y")
served, left, absorbed = SIM_DETAIL(X, L[k:k + 1])   # each (2, 24, Z)
util = served / (cap + X)[:, None, :]                # share of piles in use
hour_unmet = left.sum(-1)                            # (2, 24)
print(f"plan: {int(plan.sum())} ports in {int((plan>0).sum())} zones (from {run.name}); day shown: {day} x{GROWTH} growth; stuck readings replaced by medians")
print(f"unmet that day: no new ports {hour_unmet[0].sum():.0f}, plan {hour_unmet[1].sum():.0f} port-hours "
      f"({100*(1-hour_unmet[1].sum()/hour_unmet[0].sum()):.0f}% less)")

fig = plt.figure(figsize=(12, 8))
gs = fig.add_gridspec(2, 2, height_ratios=[3.2, 1], hspace=0.22, wspace=0.05, top=0.86)
axm = [fig.add_subplot(gs[0, i]) for i in range(2)]; axl = fig.add_subplot(gs[1, :])
size = 6 + 0.9 * np.sqrt(cap) * 3
titles = ["No new ports", f"Your plan: +{int(plan.sum())} ports in {int((plan>0).sum())} zones"]
dots, reds, blues, txt = [], [], [], []
for i, ax in enumerate(axm):
    ax.set_xticks([]); ax.set_yticks([]); ax.set_title(titles[i], fontsize=13, loc="left")
    for s in ax.spines.values(): s.set_color("#cbd5e0")
    dots.append(ax.scatter(xy[:, 0], xy[:, 1], s=size, c=util[i, 0], cmap="YlOrRd", vmin=0, vmax=1, edgecolors="none"))
    blues.append(ax.scatter(xy[:, 0], xy[:, 1], s=0, facecolors="none", edgecolors="#2b6cb0", linewidths=1.6))
    reds.append(ax.scatter(xy[:, 0], xy[:, 1], s=0, marker="x", c="#9b2c2c", linewidths=2))
    if i == 1:
        m = plan > 0
        ax.scatter(xy[m, 0], xy[m, 1], s=size[m] + 70, facecolors="none", edgecolors="#2f855a", linewidths=2.2)
    txt.append(ax.set_title("", loc="right", fontsize=12, color="#9b2c2c"))
fig.legend(handles=[Line2D([], [], marker="o", ls="", color="#e53e3e", label="zone (colour = share of piles in use)"),
                       Line2D([], [], marker="o", ls="", mfc="none", mec="#2b6cb0", label="took in drivers from full neighbours"),
                       Line2D([], [], marker="x", ls="", color="#9b2c2c", label="drivers left without a charger"),
                       Line2D([], [], marker="o", ls="", mfc="none", mec="#2f855a", mew=2, label="zone with new ports")],
              loc="upper center", bbox_to_anchor=(0.5, 0.935), ncol=4, fontsize=10, frameon=False)
h = np.arange(24)
for i, (c, lab) in enumerate((("#718096", "no new ports"), ("#2f855a", "your plan"))):
    axl.plot(h, hour_unmet[i], color=c, lw=2.2, label=lab)
vline = axl.axvline(0, color="#1a202c", lw=1)
axl.set_xlim(0, 23); axl.set_xticks(range(0, 24, 3)); axl.set_xlabel("hour of the day")
axl.set_ylabel("unmet port-hours"); axl.legend(frameon=False, fontsize=10, loc="upper left"); axl.spines[["top", "right"]].set_visible(False)
sup = fig.suptitle("", fontsize=14, x=0.125, ha="left")

def frame(t):
    for i in range(2):
        dots[i].set_array(util[i, t])
        blues[i].set_sizes(np.where(absorbed[i, t] > 0.5, 25 + 40 * np.sqrt(absorbed[i, t]), 0))
        reds[i].set_sizes(np.where(left[i, t] > 0.05, 20 + 45 * np.sqrt(left[i, t]), 0))
        txt[i].set_text(f"unmet so far: {hour_unmet[i, :t+1].sum():.0f}")
    vline.set_xdata([t, t])
    sup.set_text(f"Spill-over simulator, one busy held-out day ({day}, demand x{GROWTH}) — hour {t:02d}:00")
    return dots + blues + reds + txt + [vline, sup]

ani = animation.FuncAnimation(fig, frame, frames=24, interval=600, blit=False)
out = res / "visuals"; out.mkdir(parents=True, exist_ok=True)
ani.save(out / "simulator_day.gif", writer=animation.PillowWriter(fps=2), dpi=80)
frame(int(np.argmax(hour_unmet[0]))); fig.savefig(out / "simulator_peak_hour.png", dpi=150, bbox_inches="tight")
print("saved:", out / "simulator_day.gif", "and", out / "simulator_peak_hour.png")
plt.close(fig)
from IPython.display import Image, display
display(Image(filename=str(out / "simulator_day.gif")))
