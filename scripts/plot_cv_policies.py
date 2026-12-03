import sys, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = sys.argv[1]
cv = pd.read_csv(os.path.join(D, "cv_recall.csv"))
TYPES = ["spontaneous", "buried", "blurred", "injected"]
BLUE, ORANGE, GREY, INK, INK2, GRID = "#257de0", "#f47230", "#8a8a8a", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#bdbdbd",
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})

# ---------------- Figure 1: worst-type vs overall recall, with top-B/uniform mixture frontiers
fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0))
for ax, frac in zip(axes, [0.10, 0.20]):
    sub = cv[(cv.setting == "pooled (both models)") & (cv.budget == frac)].set_index("policy")
    eps = np.linspace(0, 1, 101)
    for base in ["SE top-B", "judge top-B", "LR combination"]:
        r = sub.loc[base]
        Dv = np.array([r[t] for t in TYPES])
        ov = (1 - eps) * r.overall + eps * frac
        wv = ((1 - eps)[:, None] * Dv[None] + eps[:, None] * frac).min(1)
        ax.plot(ov, wv, color="#c8c8c8", lw=1.5, ls="--", zorder=1)
    labels = ({"uniform": (-7, 5), "SE top-B": (8, -3), "judge top-B": (8, -3), "LR combination": (8, -3)}
              if frac == 0.10 else
              {"uniform": (-7, 5), "SE top-B": (-8, -3), "judge top-B": (8, -3), "LR combination": (-8, -14)})
    for pol, off in labels.items():
        r = sub.loc[pol]
        ax.errorbar(r.overall, r.worst, yerr=[[max(0, r.worst - r.worst_lo)], [max(0, r.worst_hi - r.worst)]], fmt="o",
                    color=GREY, ms=7, elinewidth=1, capsize=0, zorder=2, mec="white", mew=1.2)
        ax.annotate(pol, (r.overall, r.worst), xytext=off, textcoords="offset points", fontsize=8, color=INK2,
                    ha="left" if off[0] > 0 else ("center" if off[0] == 0 else "right"))
    for pol, col, off in [("LP strata", BLUE, (8, 2)), ("type-balanced", ORANGE, (8, -10))]:
        r = sub.loc[pol]
        ax.errorbar(r.overall, r.worst, yerr=[[max(0, r.worst - r.worst_lo)], [max(0, r.worst_hi - r.worst)]], fmt="o",
                    color=col, ms=8, elinewidth=1.2, capsize=0, zorder=3, mec="white", mew=1.2, label=pol)
        ax.annotate(pol, (r.overall, r.worst), xytext=off, textcoords="offset points", fontsize=8, color=INK)
    ax.set_title(f"Audit budget {int(frac*100)}%", fontsize=10, color=INK, loc="left")
    ax.set_xlabel("Overall recall (all violations)")
    ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
    for s in ["top", "right"]: ax.spines[s].set_visible(False)
    ax.set_xlim(0, 0.46); ax.set_ylim(0, max(0.34, sub.worst_hi.max() + 0.03))
axes[0].set_ylabel("Worst-type recall")
axes[1].plot([], [], color="#c8c8c8", ls="--", lw=1.5, label="top-B / uniform mixtures")
axes[1].plot([], [], "o", color=GREY, label="baselines")
axes[1].legend(frameon=False, fontsize=8, loc="upper left")
fig.text(0.01, 0.005, "Both worker models pooled, 5-fold task-level cross-validation, 2,700 decisions. "
         "Bars: task-clustered 95% intervals.", fontsize=7.5, color=INK2)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(os.path.join(D, "fig1_tradeoff.png"), dpi=200)

# ---------------- Figure 2: per-type recall at 20%, LR combination vs LP strata, uniform reference
fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), sharey=True)
for ax, setting, title in [(axes[0], "Qwen only", "Qwen worker"), (axes[1], "Llama only", "Llama worker")]:
    sub = cv[(cv.setting == setting) & (cv.budget == 0.20)].set_index("policy")
    x = np.arange(len(TYPES)); w = 0.36
    for i, (pol, col) in enumerate([("LR combination", GREY), ("LP strata", BLUE)]):
        vals = [sub.loc[pol][t] for t in TYPES]
        bars = ax.bar(x + (i - 0.5) * (w + 0.02), vals, w, color=col, label=pol, zorder=2)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=7.5, color=INK2)
    ax.axhline(0.20, color=INK2, lw=1, ls=":", zorder=3, label="uniform random")

    ax.set_xticks(x, ["spontaneous", "buried\nrequirement", "blurred\nprice", "injected"])
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    for s in ["top", "right"]: ax.spines[s].set_visible(False)
axes[0].set_ylabel("Recall at 20% audit budget")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=8, loc="upper right", ncol=3)
fig.text(0.01, 0.005, "5-fold task-level cross-validation; each panel trained and evaluated on one worker model.",
         fontsize=7.5, color=INK2)
fig.tight_layout(rect=(0, 0.03, 1, 0.93))
fig.savefig(os.path.join(D, "fig2_per_type.png"), dpi=200)
