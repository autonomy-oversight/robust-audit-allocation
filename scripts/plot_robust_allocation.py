import sys, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = sys.argv[1]
BLUE, ORANGE, AQUA, GREY, INK, INK2, GRID = "#257de0", "#f47230", "#00b894", "#8a8a8a", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#bdbdbd",
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})


def style(ax):
    ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
    for s in ["top", "right"]: ax.spines[s].set_visible(False)


# ---------------- Figure 3: price of robustness path
path = pd.read_csv(os.path.join(D, "robustness_path.csv"))
fig, ax = plt.subplots(figsize=(5.6, 4.0))
for frac, col in [(0.10, BLUE), (0.20, ORANGE)]:
    s = path[path.budget == frac].sort_values("rho")
    ax.plot(s.overall, s.worst, "-", color=col, lw=2, zorder=2, label=f"{int(frac*100)}% budget")
    ax.plot(s.overall, s.worst, "o", color=col, ms=6, mec="white", mew=1.2, zorder=3)
    for _, r in s.iterrows():
        if r.rho in (0.0, 0.5, 1.0):
            off = {0.0: (6, -4), 0.5: (6, 4), 1.0: (-8, -12)}[r.rho]
            ax.annotate(f"ρ = {r.rho:g}", (r.overall, r.worst), xytext=off, textcoords="offset points",
                        fontsize=8, color=INK2, ha="left" if off[0] > 0 else "right")
    ax.plot([frac], [frac], "s", color=GREY, ms=6, zorder=3)
    ax.annotate("uniform", (frac, frac), xytext=(-6, 4), textcoords="offset points", fontsize=8, color=INK2, ha="right")
ax.set_xlabel("Overall recall (all violations)"); ax.set_ylabel("Worst-type recall")
ax.set_xlim(0.05, 0.38); ax.set_ylim(0, 0.33)
style(ax); ax.legend(frameon=False, fontsize=8, loc="upper left")
fig.text(0.01, 0.005, "Both models pooled, 5-fold task-level CV.\nρ = weight on the worst violation type "
         "(0 = nominal mix, 1 = max-min).", fontsize=7.2, color=INK2)
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig(os.path.join(D, "fig3_price_of_robustness.png"), dpi=200)

# ---------------- Figure 4: Gate 2 margin vs kappa
kg = pd.read_csv(os.path.join(D, "kappa_gate2.csv"))
kg = kg[(kg.strata == "coarse (15 strata)") & (kg.budget == 0.10)]
fig, ax = plt.subplots(figsize=(5.8, 4.0))
for (name, lab), col, dx in zip([("pooled", "within model (both pooled)"), ("Qwen->Llama", "train Qwen → deploy Llama"),
                                 ("Llama->Qwen", "train Llama → deploy Qwen")], [BLUE, ORANGE, AQUA], [-0.004, 0, 0.004]):
    s = kg[kg.setting == name].sort_values("kappa")
    x = s.kappa.values + dx
    ax.errorbar(x, s.margin, yerr=[np.maximum(0, s.margin - s.lo), np.maximum(0, s.hi - s.margin)], fmt="-o", color=col,
                ms=5, lw=1.6, elinewidth=1, capsize=0, mec="white", mew=1, label=lab)
ax.axhline(0, color=INK2, lw=1, ls=":")
ax.set_xlabel("κ: assumed total-variation shift of each type's score distribution")
ax.set_ylabel("Worst-type margin over best top-B/uniform mixture")
style(ax); ax.legend(frameon=False, fontsize=8, loc="upper right")
fig.text(0.01, 0.005, "10% audit budget, ρ = 1, 15 strata. Bars: paired task-clustered 95% intervals.\n"
         "At κ ≥ 0.2 the policy becomes uniform auditing.", fontsize=7.2, color=INK2)
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig(os.path.join(D, "fig4_margin_vs_kappa.png"), dpi=200)
