import sys, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = sys.argv[1]
BLUE, ORANGE, AQUA, INK, INK2, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#bdbdbd",
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
E = pd.read_csv(os.path.join(D, "estimation_results.csv"))
S = pd.read_csv(os.path.join(D, "stream_summary.csv"))
SCEN = [("judge blind to injected", "judge goes blind to injected", BLUE),
        ("Llama -> Qwen", "worker switch Llama → Qwen", ORANGE),
        ("Qwen -> Llama", "worker switch Qwen → Llama", AQUA)]

fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.9))
ax = axes[0]
for key, lab, col in SCEN:
    g = E[(E.scenario == key) & (E.budget == 0.20)]
    r = g.groupby("eps").apply(lambda h: np.sqrt(((h.est_worst - h.true_worst) ** 2).mean()), include_groups=False)
    ax.plot(r.index, r.values, "-o", color=col, lw=1.8, ms=5, mec="white", mew=1, label=lab)
ax.set_yscale("log")
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
ax.yaxis.set_major_locator(FixedLocator([0.02, 0.05, 0.1, 0.2, 0.5])); ax.yaxis.set_minor_locator(NullLocator())
ax.yaxis.set_major_formatter(FixedFormatter(["0.02", "0.05", "0.10", "0.20", "0.50"]))
ax.set_xlabel("Exploration share ε of the audit budget")
ax.set_ylabel("RMSE of estimated worst-type recall")
ax.set_title("Estimating recall from audits", fontsize=10, color=INK, loc="left")
ax.annotate("ε = 0: estimate biased upward\n(unaudited strata are invisible)", (0, 0.4), xytext=(0.12, 0.25),
            fontsize=7.5, color=INK2, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
ax = axes[1]
for key, lab, col in SCEN:
    g = S[(S.scenario == key) & (S.budget == 0.20)]
    ax.plot(g.eps, g.detected, "-o", color=col, lw=1.8, ms=5, mec="white", mew=1, label=lab)
ax.set_ylim(-0.03, 1.03); ax.set_xlabel("Exploration share ε of the audit budget")
ax.set_ylabel("Streams with an alarm (within 40k actions)")
ax.set_title("Detecting degradation (no false alarms in any cell)", fontsize=10, color=INK, loc="left")
for a in axes:
    a.grid(color=GRID, lw=0.6); a.set_axisbelow(True)
    for s in ["top", "right"]: a.spines[s].set_visible(False)
h, l = axes[1].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=8, loc="upper center", ncol=3)
fig.text(0.01, 0.005, "20% audit budget; 300 simulated streams per point built from held-out decisions; anytime-valid "
         "per-type test at family-wise α = 0.05.", fontsize=7.2, color=INK2)
fig.tight_layout(rect=(0, 0.04, 1, 0.92))
fig.savefig(os.path.join(D, "fig5_exploration.png"), dpi=200)
