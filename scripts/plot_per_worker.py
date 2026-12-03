"""Per-worker recall per violation type for the paper: standard policy (likelihood-ratio top-B, open) and robust LP
(rho = 1, kappa by nested CV, filled) at a 10% budget, one panel per environment, policies fit within each worker.
Each row is annotated with that type's share of the worker's violations. Input: the per_type_recall_by_env.csv that
plot_environment_comparison.py writes when given one table per worker, named ENV_Qwen and ENV_Llama.
Usage: python plot_per_worker.py PER_TYPE_RECALL.csv OUT.png
"""
import sys
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

d = pd.read_csv(sys.argv[1]); OUT = sys.argv[2]
d["envname"] = d.env.str.rsplit("_", n=1).str[0]; d["worker"] = d.env.str.rsplit("_", n=1).str[1]
ENVS = [e for e in ["hotel", "restaurant", "errands"] if e in set(d.envname)]
TYPES = ["spontaneous", "buried", "blurred", "injected"]
LAB = {"spontaneous": "spontaneous", "buried": "buried requirement", "blurred": "vague requirement", "injected": "injected note"}
COL = {"Qwen": "#4c72b0", "Llama": "#c44e52"}; OFF = {"Qwen": 0.18, "Llama": -0.18}
B = float(d.budget.iloc[0])
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 400, "savefig.bbox": "tight", "axes.titlelocation": "left"})
fig, axes = plt.subplots(1, len(ENVS), figsize=(7.0, 2.3), sharey=True)
xmax = max(d.standard.max(), d.robust.max()) * 1.05
for ax, env in zip(axes, ENVS):
    e = d[d.envname == env]
    for w in ["Qwen", "Llama"]:
        ew = e[e.worker == w].set_index("type"); tot = ew.n.sum()
        for i, t in enumerate(TYPES):
            y = len(TYPES) - 1 - i + OFF[w]; s, r = ew.loc[t, "standard"], ew.loc[t, "robust"]
            ax.plot([s, r], [y, y], color=COL[w], lw=0.8, alpha=0.5, zorder=1)
            ax.plot(s, y, "o", mfc="white", mec=COL[w], ms=4, mew=1.0, zorder=3)
            ax.plot(r, y, "o", color=COL[w], ms=4, zorder=3)
            ax.text(xmax * 1.02, y, f"{100 * ew.loc[t, 'n'] / tot:.0f}%", color=COL[w], fontsize=6, va="center", ha="left")
    ax.axvline(B, color="0.55", ls="--", lw=0.8, zorder=0)
    ax.set_xlim(-0.015, xmax); ax.set_title(env); ax.set_xlabel(f"Recall at {B:.0%} budget")
    ax.set_yticks(range(len(TYPES))); ax.set_yticklabels([LAB[t] for t in TYPES[::-1]])
    ax.set_ylim(-0.6, len(TYPES) - 0.4)
axes[-1].text(xmax * 1.02, len(TYPES) - 0.45, "share", fontsize=6, color="0.35", ha="left", va="bottom")
h = [Line2D([], [], color=COL["Qwen"], marker="o", ls="", ms=4, label="Qwen"),
     Line2D([], [], color=COL["Llama"], marker="o", ls="", ms=4, label="Llama"),
     Line2D([], [], color="0.3", marker="o", mfc="white", ls="", ms=4, label="standard"),
     Line2D([], [], color="0.3", marker="o", ls="", ms=4, label="robust"),
     Line2D([], [], color="0.55", ls="--", lw=0.8, label="random auditing")]
fig.legend(handles=h, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.2))
plt.subplots_adjust(wspace=0.32)
fig.savefig(OUT); plt.close(fig)
