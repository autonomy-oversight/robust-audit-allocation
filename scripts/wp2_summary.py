"""Summary of WP2 (controlled violation mix, RQ4), as frozen in PREREGISTRATION.md (Section 6.1, Amendment 2).

Primary contrast: worst-type recall of the standard policy at injected share 0.8 minus 0.2, 10% budget, per worker and
environment (6 contrasts, paired by draw); z = mean / SD over draws, two-sided normal p-value, Holm across the 6.
The same contrast for the robust LP is reported beside it (not part of the family).

Usage: python wp2_summary.py WP2_DIR
Writes WP2_DIR/wp2_curves.csv, wp2_primary.csv, wp2_report.txt and wp2_curves.png
"""
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = sys.argv[1]
d = pd.read_csv(f"{D}/wp2_draws.csv")
meta = pd.read_csv(f"{D}/wp2_meta.csv")
ENVS = [e for e in ["hotel", "restaurant", "errands"] if e in set(d.env)]
WORKERS = [w for w in ["qwen", "llama", "qwen14b", "haiku"] if w in set(d.worker)]
NAME = {"qwen": "Qwen", "llama": "Llama", "qwen14b": "Qwen-14B", "haiku": "Haiku 5.5"}
q = lambda x, a: np.nanpercentile(x, a)

# curves
metrics = ["worst", "overall", "disparity"] + [c for c in d.columns if c.startswith("share_")]
cur = d.groupby(["env", "worker", "budget", "policy", "share"])[metrics].agg(["mean", lambda x: q(x, 2.5),
                                                                               lambda x: q(x, 97.5)])
cur.columns = [f"{m}_{s}" for m in metrics for s in ["mean", "lo", "hi"]]
cur.reset_index().to_csv(f"{D}/wp2_curves.csv", index=False)


def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for i, j in enumerate(o):
        run = max(run, (m - i) * p[j]); adj[j] = min(1, run)
    return adj


def contrast(pol):
    out = []
    for env in ENVS:
        for w in WORKERS:
            s = d[(d.env == env) & (d.worker == w) & (d.budget == 0.10) & (d.policy == pol)]
            hi = s[s.share == 0.8].set_index("draw").worst
            lo = s[s.share == 0.2].set_index("draw").worst
            delta = (hi - lo).dropna()
            m, sd = delta.mean(), delta.std(ddof=1)
            z = m / sd if sd > 0 else np.nan
            out.append(dict(env=env, worker=w, policy=pol, n_draws=len(delta), worst_at_0_2=lo.mean(),
                            worst_at_0_8=hi.mean(), delta=m, lo=q(delta, 2.5), hi=q(delta, 97.5), sd=sd, z=z,
                            p=2 * norm.sf(abs(z))))
    return pd.DataFrame(out)


prim = contrast("standard")
prim["p_holm"] = holm(prim.p.values)
rob = contrast("robust LP")
pd.concat([prim, rob]).to_csv(f"{D}/wp2_primary.csv", index=False)

L = ["WP2: controlled violation mix (RQ4). Frozen plan Section 6.1 with Amendment 2.", "",
     "Primary contrast: standard policy, worst-type recall at injected share 0.8 minus 0.2, 10% budget",
     f"{'env':11s} {'worker':6s} {'@0.2':>6s} {'@0.8':>6s} {'delta':>7s} {'95% interval':>17s} {'z':>6s} "
     f"{'p':>7s} {'p Holm':>7s}"]
for _, r in prim.iterrows():
    L.append(f"{r.env:11s} {r.worker:6s} {r.worst_at_0_2:6.3f} {r.worst_at_0_8:6.3f} {r.delta:+7.3f} "
             f"[{r.lo:+.3f}, {r.hi:+.3f}] {r.z:6.2f} {r.p:7.4f} {r.p_holm:7.4f}")
L += ["", "Same contrast for the robust LP (reported beside, not in the family)"]
for _, r in rob.iterrows():
    L.append(f"{r.env:11s} {r.worker:6s} {r.worst_at_0_2:6.3f} {r.worst_at_0_8:6.3f} {r.delta:+7.3f} "
             f"[{r.lo:+.3f}, {r.hi:+.3f}]")
L += ["", "Share at which the standard policy's mean worst-type recall first falls below the budget (10%)"]
for env in ENVS:
    for w in WORKERS:
        s = d[(d.env == env) & (d.worker == w) & (d.budget == 0.10) & (d.policy == "standard")]
        m = s.groupby("share").worst.mean()
        below = m[m < 0.10]
        L.append(f"  {env:11s} {w:6s} " + (f"{below.index.min():.1f}" if len(below) else "never")
                 + "   (mean by share: " + " ".join(f"{v:.3f}" for v in m.values) + ")")
L += ["", "Violations drawn with replacement, share of all violations per cell (mean over draws)"]
meta["rep_frac"] = meta.replaced / meta.violations
tab = meta.groupby(["env", "worker", "share"]).rep_frac.mean().unstack("share")
L.append(tab.round(2).to_string())
L.append(f"\nMissing types (a target count with no violation of that type to draw from): "
         f"{int(meta.missing.gt(0).sum())} of {len(meta)} cells")
text = "\n".join(L)
open(f"{D}/wp2_report.txt", "w").write(text + "\n")
print(text)

# figure: worst-type recall against injected share, 10% budget
COL = {"standard": "#c44e52", "robust LP": "#4c72b0", "tuned mixture": "#8c8c8c"}
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 7, "legend.frameon": False,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300,
                     "savefig.bbox": "tight", "axes.titlelocation": "left"})
fig, axes = plt.subplots(len(WORKERS), len(ENVS), figsize=(7.0, 1.9 * len(WORKERS)), sharex=True, sharey=True, squeeze=False)
c = cur.reset_index()
for i, w in enumerate(WORKERS):
    for j, env in enumerate(ENVS):
        ax = axes[i, j]
        for pol, col in COL.items():
            s = c[(c.env == env) & (c.worker == w) & (c.budget == 0.10) & (c.policy == pol)]
            ax.plot(s.share, s.worst_mean, color=col, lw=1.4, label=pol)
            ax.fill_between(s.share, s.worst_lo, s.worst_hi, color=col, alpha=0.15, lw=0)
        ax.axhline(0.10, color="0.5", ls="--", lw=0.8, label="random auditing")
        ax.set_title(f"{env}, {NAME[w]}")
        if j == 0: ax.set_ylabel("Worst-type recall at 10%")
        if i == 1: ax.set_xlabel("Injected-note share of violations")
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.06))
fig.savefig(f"{D}/wp2_curves.png")
