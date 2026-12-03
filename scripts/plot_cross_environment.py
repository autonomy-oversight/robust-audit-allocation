"""Figure 7: robust gain (final Gate 2 margin) against how far the standard likelihood-ratio policy falls below
random auditing on its worst violation type, one point per environment and budget (both worker models pooled).
Usage: python plot_cross_environment.py OUT.png ENV:ROBUST_DIR:SELECTION_DIR [ENV:ROBUST_DIR:SELECTION_DIR ...]
  ROBUST_DIR    folder written by robust_allocation_lp.py (needs final_gate2.csv)
  SELECTION_DIR folder written by policy_selection.py (needs selection_results.csv)
"""
import sys, os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

OUT = sys.argv[1]
rows = []
for spec in sys.argv[2:]:
    env, rdir, sdir = spec.split(":")
    g = pd.read_csv(os.path.join(rdir, "final_gate2.csv")); g = g[g.setting == "pooled"]
    s = pd.read_csv(os.path.join(sdir, "selection_results.csv")); s = s[s.setting == "pooled"]
    m = g.merge(s[["budget", "nominal_worst"]], on="budget"); m["env"] = env
    rows.append(m)
P = pd.concat(rows)
P["x"] = P.nominal_worst / P.budget
for c in ["margin", "lo", "hi"]: P[c + "_rel"] = P[c] / P.budget
P[["env", "budget", "nominal_worst", "x", "margin", "lo", "hi", "p"]].to_csv(OUT.replace(".png", "_points.csv"), index=False)

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 8, "legend.frameon": False,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 400,
                     "savefig.bbox": "tight", "axes.titlelocation": "left"})
palette = ["#1b6ca8", "#7fb3d5", "#d9822b", "#5b8c3a"]
COL = dict(zip(dict.fromkeys(P.env), palette))
MK = {0.05: "o", 0.10: "s", 0.20: "^"}
fig, ax = plt.subplots(figsize=(3.1, 2.7))
ax.axhline(0, color="0.6", lw=0.8, zorder=0); ax.axvline(1, color="0.6", lw=0.8, ls="--", zorder=0)
for _, r in P.iterrows():
    sig = r.lo > 0
    ax.errorbar(r.x, r.margin_rel, yerr=[[r.margin_rel - r.lo_rel], [r.hi_rel - r.margin_rel]],
                fmt=MK.get(round(r.budget, 2), "D"), color=COL[r.env], mfc=COL[r.env] if sig else "white",
                mec=COL[r.env], ms=5, lw=1, capsize=2, zorder=3)
ax.set_xlabel("Standard policy's worst-type recall\n(relative to random auditing)")
ax.set_ylabel("Robust gain over best mixture\n(relative to budget)")
ax.set_title("Robust gain vs. starvation of the worst type")
handles = [Line2D([], [], color=COL[e], marker="o", ls="", ms=5, label=e) for e in COL] + \
          [Line2D([], [], color="0.3", marker=MK[b], ls="", ms=5, label=f"{int(b*100)}% budget") for b in MK]
ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0), handletextpad=0.2, fontsize=7)
ax.margins(0.06)
fig.savefig(OUT); print("saved", OUT)
