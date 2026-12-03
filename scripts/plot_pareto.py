"""Pareto view for the paper: overall recall (x) against worst-type recall (y), one panel per environment, budgets 10%
and 20%. Shows the standard policy (likelihood-ratio top-B, out-of-fold), its mixtures with uniform auditing, the robust
LP path over rho (rho = weight on the worst type, kappa = 0; from robust_allocation_lp.py's robustness_path.csv) and
uniform auditing. Both workers pooled, 5-fold task-level CV.
Usage: python plot_pareto.py OUT.png ENV:DECISIONS_TABLE.csv:ROBUST_DIR [ENV:...]
"""
import sys, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import allocation_core as core
from allocation_core import T
from selection_common import nominal_fit

OUT = sys.argv[1]; specs = [a.split(":") for a in sys.argv[2:]]
BUD = {0.10: "#4c72b0", 0.20: "#dd8452"}
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 400, "savefig.bbox": "tight", "axes.titlelocation": "left"})
fig, axes = plt.subplots(1, len(specs), figsize=(7.0, 2.35), sharey=True)
rows = []
for ax, (env, table, rdir) in zip(axes, specs):
    df = core.load_table(table); t = df.tidx.values; viol = t >= 0
    path = pd.read_csv(os.path.join(rdir, "robustness_path.csv"))
    for b, col in BUD.items():
        p = np.full(len(df), np.nan)
        for k in range(5):
            tr = df[(df.fold != k).values]; m = (df.fold == k).values
            p[m] = nominal_fit(tr)(df[m], b)
        D = np.array([p[t == i].mean() for i in range(T)]); o = p[viol].mean()
        eps = np.linspace(0, 1, 101)
        mw = [((1 - e) * D + e * b).min() for e in eps]; mo = [(1 - e) * o + e * b for e in eps]
        ax.plot(mo, mw, color=col, lw=0.9, ls=":", zorder=1)
        ax.plot(o, D.min(), "o", color=col, mfc="white", ms=4.5, zorder=3)
        pp = path[path.budget.round(2) == b].sort_values("rho")
        ax.plot(pp.overall, pp.worst, "-", color=col, lw=1.2, zorder=2)
        r1 = pp[pp.rho == pp.rho.max()].iloc[0]
        ax.plot(r1.overall, r1.worst, "o", color=col, ms=4.5, zorder=3)
        ax.plot(b, b, "s", color="0.45", ms=3.5, zorder=3)
        rows.append(dict(env=env, budget=b, standard_overall=o, standard_worst=D.min(),
                         robust_overall=r1.overall, robust_worst=r1.worst))
    ax.set_title(env); ax.set_xlabel("Overall recall")
axes[0].set_ylabel("Worst-type recall")
h = [Line2D([], [], color="0.3", marker="o", mfc="white", ls="", ms=4.5, label="standard (top-B)"),
     Line2D([], [], color="0.3", ls=":", lw=0.9, label="standard + uniform mixture"),
     Line2D([], [], color="0.3", lw=1.2, label="robust LP path (ρ from 0 to 1)"),
     Line2D([], [], color="0.3", marker="o", ls="", ms=4.5, label="robust LP, ρ = 1"),
     Line2D([], [], color="0.45", marker="s", ls="", ms=3.5, label="uniform auditing")] + \
    [Line2D([], [], color=c, lw=1.2, label=f"{int(b*100)}% budget") for b, c in BUD.items()]
fig.legend(handles=h, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.33), handletextpad=0.4, columnspacing=1.2)
fig.subplots_adjust(wspace=0.08)
fig.savefig(OUT); pd.DataFrame(rows).to_csv(OUT.rsplit(".", 1)[0] + "_points.csv", index=False); print("saved", OUT)
