"""Summary of WP3 (calibration-to-deployment shift, RQ5), as frozen in PREREGISTRATION.md (Section 6.2, Amendment 2).

Primary metric: mean worst-type regret against the oracle LP over the 42 (c, d) pairs with c != d, 10% budget, per
worker and environment. Primary comparisons: robust LP against nominal LP and against standard (12 comparisons,
paired by draw); z = mean difference / SD over draws, two-sided normal p-value, Holm across the 12. Reported beside
each: the mean loss in overall recall against the standard policy over the same pairs.

Usage: python wp3_summary.py WP3_DIR
Writes WP3_DIR/wp3_primary.csv, wp3_cells.csv, wp3_report.txt and wp3_heatmaps.png
"""
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

D = sys.argv[1]
d = pd.read_csv(f"{D}/wp3_draws.csv")
ENVS = [e for e in ["hotel", "restaurant", "errands"] if e in set(d.env)]
WORKERS = [w for w in ["qwen", "llama", "qwen14b", "haiku"] if w in set(d.worker)]
NAME = {"qwen": "Qwen", "llama": "Llama", "qwen14b": "Qwen-14B", "haiku": "Haiku 5.5"}
q = lambda x, a: np.nanpercentile(x, a)


def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for i, j in enumerate(o):
        run = max(run, (m - i) * p[j]); adj[j] = min(1, run)
    return adj


off = d[(d.cal - d.dep).abs() > 1e-9]
b10 = off[off.budget == 0.10]
wide = b10.pivot_table(index=["env", "worker", "draw", "cal", "dep"], columns="policy", values="worst")
wide_o = b10.pivot_table(index=["env", "worker", "draw", "cal", "dep"], columns="policy", values="overall")
reg = pd.DataFrame({pol: wide["oracle LP"] - wide[pol] for pol in wide.columns if pol != "oracle LP"})
per_draw = reg.groupby(["env", "worker", "draw"]).mean()
cost = (wide_o["standard"] - wide_o["robust LP"]).groupby(["env", "worker", "draw"]).mean()
n_pairs = b10.groupby(["env", "worker", "draw"]).apply(lambda g: g[["cal", "dep"]].drop_duplicates().shape[0])

rows = []
for env in ENVS:
    for w in WORKERS:
        x = per_draw.loc[(env, w)]
        for other in ["nominal LP", "standard"]:
            diff = x[other] - x["robust LP"]          # > 0: robust has lower regret
            m, sd = diff.mean(), diff.std(ddof=1)
            z = m / sd if sd > 0 else np.nan
            rows.append(dict(env=env, worker=w, comparison=f"robust vs {other}", n_draws=len(diff),
                             pairs=int(n_pairs.loc[(env, w)].iloc[0]),
                             regret_robust=x["robust LP"].mean(), regret_other=x[other].mean(),
                             advantage=m, lo=q(diff, 2.5), hi=q(diff, 97.5), sd=sd, z=z, p=2 * norm.sf(abs(z)),
                             overall_cost_vs_standard=cost.loc[(env, w)].mean()))
prim = pd.DataFrame(rows)
prim["p_holm"] = holm(prim.p.values)
prim.to_csv(f"{D}/wp3_primary.csv", index=False)

cells = d.groupby(["env", "worker", "budget", "policy", "cal", "dep"])[["worst", "overall", "raw_rate"]].mean()
cells.reset_index().to_csv(f"{D}/wp3_cells.csv", index=False)

L = ["WP3: calibration-to-deployment shift (RQ5). Frozen plan Section 6.2 with Amendment 2.", "",
     "Primary: mean worst-type regret against the oracle over the 42 pairs with c != d, 10% budget.",
     "Advantage = other policy's regret minus robust LP's (positive: robust closer to the oracle).", "",
     f"{'env':11s} {'worker':6s} {'comparison':22s} {'regret R':>8s} {'regret O':>8s} {'adv.':>7s} "
     f"{'95% interval':>17s} {'z':>6s} {'p Holm':>7s} {'overall cost':>12s}"]
for _, r in prim.iterrows():
    L.append(f"{r.env:11s} {r.worker:6s} {r.comparison:22s} {r.regret_robust:8.3f} {r.regret_other:8.3f} "
             f"{r.advantage:+7.3f} [{r.lo:+.3f}, {r.hi:+.3f}] {r.z:6.2f} {r.p_holm:7.4f} "
             f"{r.overall_cost_vs_standard:+12.3f}")
L += ["", "Mean regret against the oracle by policy (10% budget, c != d)"]
L.append(per_draw.groupby(["env", "worker"]).mean().round(3).to_string())
L += ["", "Realized audit rate before rescaling, as a multiple of the budget (all cells, all budgets)"]
lp = d[d.policy.isin(["robust LP", "nominal LP", "oracle LP"])].copy()
lp["ratio"] = lp.raw_rate / lp.budget
L.append(lp.groupby(["policy"]).ratio.describe()[["mean", "min", "25%", "75%", "max"]].round(2).to_string())
L.append("")
L.append("Budget violation |rate - B| / B of the robust LP before rescaling, by environment (mean, 95th percentile)")
rl = lp[lp.policy == "robust LP"]
L.append(rl.assign(v=(rl.ratio - 1).abs()).groupby(["env"]).v.agg(["mean", lambda x: q(x, 95)]).round(3).to_string())
text = "\n".join(L)
open(f"{D}/wp3_report.txt", "w").write(text + "\n")
print(text)

# heatmaps: worst-type recall at 10%, standard and robust, per environment and worker
plt.rcParams.update({"font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6,
                     "ytick.labelsize": 6, "savefig.dpi": 300, "savefig.bbox": "tight"})
c10 = cells.reset_index(); c10 = c10[c10.budget == 0.10]
fig, axes = plt.subplots(len(ENVS), 2 * len(WORKERS), figsize=(1.75 * 2 * len(WORKERS), 1.55 * len(ENVS) + 0.4), sharex=True, sharey=True, squeeze=False)
axes = np.atleast_2d(axes)
norm_ = TwoSlopeNorm(vmin=0.0, vcenter=0.10, vmax=max(0.2, c10[c10.policy.isin(["standard", "robust LP"])].worst.max()))
for i, env in enumerate(ENVS):
    for j, (w, pol) in enumerate([(w, p) for w in WORKERS for p in ["standard", "robust LP"]]):
        ax = axes[i, j]
        s = c10[(c10.env == env) & (c10.worker == w) & (c10.policy == pol)]
        M = s.pivot(index="cal", columns="dep", values="worst")
        im = ax.imshow(M.values, origin="lower", aspect="auto", cmap="RdBu", norm=norm_)
        ax.set_xticks(range(len(M.columns))); ax.set_xticklabels([f"{x:.1f}" if round(x * 10) % 2 == 0 else "" for x in M.columns])
        ax.set_yticks(range(len(M.index))); ax.set_yticklabels([f"{x:.2f}" for x in M.index])
        for a, c in enumerate(M.index):
            for b_, dd in enumerate(M.columns):
                if abs(c - dd) < 1e-9:
                    ax.add_patch(plt.Rectangle((b_ - 0.5, a - 0.5), 1, 1, fill=False, ec="0.2", lw=0.6))
        if i == 0: ax.set_title(f"{NAME[w]}, {pol}")
        if j == 0: ax.set_ylabel(f"{env}\ncalibration share")
        if i == len(ENVS) - 1: ax.set_xlabel("deployment share")
cb = fig.colorbar(im, ax=axes, shrink=0.8, pad=0.02)
cb.set_label("worst-type recall at 10% (white = random auditing)")
fig.savefig(f"{D}/wp3_heatmaps.png")
