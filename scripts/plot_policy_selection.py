"""Figure 6: how often each policy-selection rule picks the right policy, as a function of the number of randomly
audited actions (10% budget, both worker models pooled).
Usage: python plot_policy_selection.py <outdir_env1> [<outdir_env2> ...]   (folders written by policy_selection.py)
The figure is saved next to the first folder's parent as fig6_policy_selection.png.
"""
import sys, os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

dirs = sys.argv[1:]
B = pd.concat([pd.read_csv(os.path.join(d, "selection_audits_needed.csv")) for d in dirs])
B = B[(B.setting == "pooled") & (B.budget == 0.10)]
G = B.groupby(["env", "n_audits"])[["p_agree", "p_agree_ci"]].mean().reset_index()
F = B.drop_duplicates(["env", "fold"])
nfull = {e: (int(g.full_label_switch.sum()), len(g)) for e, g in F.groupby("env")}

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 8, "legend.frameon": False,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 400,
                     "savefig.bbox": "tight", "axes.titlelocation": "left"})
palette = ["#1b6ca8", "#7fb3d5", "#d9822b", "#5b8c3a"]
envs = list(dict.fromkeys(B.env))
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True)
for ax, col, title in [(axes[0], "p_agree", "Point estimate: fast, noisy"),
                       (axes[1], "p_agree_ci", "Confidence bound: cautious, slow")]:
    for c, env in zip(palette, envs):
        g = G[G.env == env]
        k, nf = nfull[env]
        lab = f"{env} (full labels: switch in {k}/{nf} folds)"
        ax.plot(g.n_audits, g[col], "-o", color=c, ms=3.5, lw=1.6, label=lab)
    ax.set_xscale("log"); ax.set_xticks([100, 250, 500, 1000, 2000, 4000])
    ax.set_xticklabels(["100", "250", "500", "1k", "2k", "4k"]); ax.minorticks_off()
    ax.set_xlabel("Randomly audited actions"); ax.set_title(title)
    ax.set_ylim(-0.04, 1.04); ax.margins(x=0.04)
axes[0].set_ylabel("P(same choice as with all labels)")
axes[1].tick_params(labelleft=False)
axes[0].legend(loc="lower right", fontsize=7)
for ax, letter, dx in [(axes[0], "a", -0.18), (axes[1], "b", -0.06)]:
    ax.text(dx, 1.02, letter, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom")
fig.subplots_adjust(wspace=0.14)
out = os.path.join(os.path.dirname(os.path.abspath(dirs[0])), "fig6_policy_selection.png")
fig.savefig(out); print("saved", out)
