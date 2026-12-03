"""Figure 6 (per worker model): robust gain over the best top-B/uniform mixture against the standard policy's worst-type
recall relative to random auditing, one point per worker model and budget, one panel per environment.
Also writes configurations.csv: per environment x model x budget, the Gate 2 margin, the robust policy's worst-type gain
and overall-recall cost against the standard policy (with paired bootstrap intervals) and the selection decisions.
Usage: python plot_by_model.py OUTDIR ENV:ROBUST_DIR:SELECTION_DIR [ENV:ROBUST_DIR:SELECTION_DIR ...]
  ROBUST_DIR    folder written by robust_allocation_lp.py (final_gate2.csv)
  SELECTION_DIR folder written by policy_selection.py (selection_results.csv)
"""
import sys, os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
rows, envs = [], []
for spec in sys.argv[2:]:
    env, rdir, sdir = spec.split(":"); envs.append(env)
    G = pd.read_csv(os.path.join(rdir, "final_gate2.csv")); S = pd.read_csv(os.path.join(sdir, "selection_results.csv"))
    for setting in ["Qwen", "Llama"]:
        for _, r in G[G.setting == setting].iterrows():
            s = S[(S.setting == setting) & (S.budget.round(2) == round(r.budget, 2))].iloc[0]
            rows.append(dict(env=env, model=setting, budget=round(r.budget, 2), margin=r.margin, lo=r.lo, hi=r.hi, p=r.p,
                             nominal_worst=s.nominal_worst, robust_gain=s.robust_gain_worst, gain_lo=s.robust_gain_worst_lo,
                             gain_hi=s.robust_gain_worst_hi, cost=s.robust_cost_overall, cost_lo=s.robust_cost_overall_lo,
                             cost_hi=s.robust_cost_overall_hi, stage1_switched=s.folds_switched,
                             two_stage_switched=s["folds_switched_two_stage_0.5"]))
P = pd.DataFrame(rows); P["x"] = P.nominal_worst / P.budget
for c in ["margin", "lo", "hi"]: P[c + "_rel"] = P[c] / P.budget
P.to_csv(os.path.join(OUT, "configurations.csv"), index=False)

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 7, "legend.frameon": False,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 400,
                     "savefig.bbox": "tight", "axes.titlelocation": "left"})
CM = {"Llama": "#c44e52", "Qwen": "#4c72b0"}; MK = {0.05: "o", 0.1: "s", 0.2: "^"}
fig, axes = plt.subplots(1, len(envs), figsize=(2.4 * len(envs), 2.7), sharey=True, squeeze=False); axes = axes[0]
for ax, env in zip(axes, envs):
    ax.axhline(0, color="0.6", lw=0.8, zorder=0); ax.axvline(1, color="0.6", lw=0.8, ls="--", zorder=0)
    for _, r in P[P.env == env].iterrows():
        sig = r.lo > 0
        ax.errorbar(r.x, r.margin_rel, yerr=[[r.margin_rel - r.lo_rel], [r.hi_rel - r.margin_rel]], fmt=MK.get(r.budget, "D"),
                    color=CM[r.model], mfc=CM[r.model] if sig else "white", mec=CM[r.model], ms=4.5, lw=0.9, capsize=1.5, zorder=3)
    ax.set_title(env); ax.set_xlabel("Standard policy's worst-type\nrecall / random auditing")
axes[0].set_ylabel("Robust gain over best mixture\n(relative to budget)")
for ax in axes[1:]: ax.tick_params(labelleft=False)
h = [Line2D([], [], color=CM[m], marker="o", ls="", ms=4.5, label=m) for m in CM] + \
    [Line2D([], [], color="0.3", marker=MK[b], ls="", ms=4.5, label=f"{int(b*100)}%") for b in MK]
axes[0].legend(handles=h, loc="lower left", ncol=2)
fig.subplots_adjust(wspace=0.08)
fig.savefig(os.path.join(OUT, "fig6_by_model.png")); print("saved", os.path.join(OUT, "fig6_by_model.png"))
