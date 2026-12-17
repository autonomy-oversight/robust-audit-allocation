"""EXPLORATORY, not part of the frozen plan (PREREGISTRATION.md): how many labels the per-type radius would need.

For each environment and worker, the type distributions over strata are estimated from all decisions and treated as
the truth. For a hypothetical number n of labeled decisions per type, the radius is
kappa(n) = min(1, sqrt((K ln 2 + ln(|T| / delta)) / (2 n))), delta = 0.05, and the per-type-radius LP of WP6 gives a
certified worst-type recall z(n). z(infinity) is the same LP with kappa = 0 (in-sample, so optimistic).
Reported per stratification and budget:
  n_above: smallest n with z(n) above random auditing (z > B + 0.001),
  n_half:  smallest n with z(n) >= B + (z(infinity) - B) / 2, half of the attainable gain,
(both left empty when z(infinity) is less than 0.005 above B)
and the same as total decisions to label uniformly at random (n divided by the rarest type's share of decisions).
Stratifications (fixed before running): the 15 strata of the paper; 3 entropy bins (zero, below / above the median
of nonzero entropy); 3 judge bins (edges at the 0.8 and 0.95 quantiles, both edges of the paper's grid).
The bound assumes independent labels; decisions come three per task, so the real need is likely higher.

Usage: python exploratory_labels_needed.py OUT hotel=TABLE restaurant=TABLE errands=TABLE
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mix_resampling as mr
from allocation_core import TYPES, T, Strata
from wp6_limited_labels import solve_kt, DELTA

OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
TABLES = dict(a.split("=", 1) for a in sys.argv[2:])
BUDGETS = [0.05, 0.10, 0.20]
GRID = np.unique(np.round(np.logspace(np.log10(10), np.log10(1e6), 161)).astype(int))


def strata_ids(df, kind):
    if kind == "15 strata (paper)":
        st = Strata(df, "coarse (15 strata)"); return st(df), 15
    if kind == "3 entropy bins":
        med = np.median(df.se[df.se > 0]); return np.digitize(df.se.values, [1e-9, med]), 3
    q = np.quantile(df.judge, [0.8, 0.95]); return np.digitize(df.judge.values, q), 3


def kap(n, K):
    return min(1.0, np.sqrt((K * np.log(2) + np.log(T / DELTA)) / (2 * n)))


rows, curves = [], []
for env, path in TABLES.items():
    for w in ["qwen", "llama"]:
        df = mr.load(path, w)
        t = df.tidx.values
        share = np.array([(t == i).mean() for i in range(T)])
        n_obs = np.array([(t == i).sum() for i in range(T)])
        for kind in ["15 strata (paper)", "3 entropy bins", "3 judge bins"]:
            k, K = strata_ids(df, kind)
            Kn = k.max() + 1
            F = np.array([np.bincount(k[t == i], minlength=Kn) / max(1, (t == i).sum()) for i in range(T)])
            n_k = np.bincount(k, minlength=Kn) / len(df)
            for B in BUDGETS:
                z_inf = solve_kt(F, n_k, B, np.zeros(T))[1]
                zs = np.array([solve_kt(F, n_k, B, np.full(T, kap(n, K)))[1] for n in GRID])
                for n, z in zip(GRID, zs):
                    curves.append(dict(env=env, worker=w, strata=kind, budget=B, n_per_type=n, certified=z))
                above = GRID[zs > B + 1e-3]; half = GRID[zs >= B + (z_inf - B) / 2 - 1e-9]
                gain = z_inf - B >= 0.005   # below this, even exact distributions give no meaningful gain
                n_a = above.min() if (gain and len(above)) else np.nan
                n_h = half.min() if (gain and len(half)) else np.nan
                rows.append(dict(env=env, worker=w, strata=kind, budget=B, z_inf=z_inf, rarest_now=n_obs.min(),
                                 n_above=n_a, n_half=n_h, total_above=n_a / share.min(), total_half=n_h / share.min(),
                                 kappa_now=kap(n_obs.min(), K)))
r = pd.DataFrame(rows); r.to_csv(f"{OUT}/labels_needed.csv", index=False)
c = pd.DataFrame(curves); c.to_csv(f"{OUT}/labels_needed_curves.csv", index=False)

pd.set_option("display.width", 200)
txt = ["EXPLORATORY (outside the frozen plan): labeled decisions per type the per-type radius would need.",
       "z_inf: best worst-type recall with exact type distributions (in-sample LP, kappa = 0).",
       "n_above / n_half: labels per type for the certified bound to exceed random auditing / reach half the gain.",
       "total_*: the same as decisions labeled uniformly at random. rarest_now: labels of the rarest type today.\n"]
for B in BUDGETS:
    txt.append(f"Budget {B:.0%}")
    x = r[r.budget == B].drop(columns="budget").set_index(["env", "worker", "strata"])
    txt.append(x.round({"z_inf": 3, "kappa_now": 3, "total_above": -1, "total_half": -1}).to_string())
    txt.append("")
open(f"{OUT}/labels_needed_report.txt", "w").write("\n".join(txt))
print("\n".join(txt[:4 + 22]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.4), sharex=True, sharey=True)
col = {"15 strata (paper)": "#1f6fb4", "3 entropy bins": "#e08a1e", "3 judge bins": "#2a9d5c"}
for i, w in enumerate(["qwen", "llama"]):
    for j, env in enumerate(TABLES):
        ax = axes[i, j]
        ax.axhline(0.10, color="#bbbbbb", lw=0.8, ls="--", label="random auditing", zorder=0)
        for kind, cl in col.items():
            x = c[(c.env == env) & (c.worker == w) & (c.strata == kind) & (c.budget == 0.10)]
            ax.plot(x.n_per_type, x.certified, color=cl, lw=1.3, label=kind)
            zi = r[(r.env == env) & (r.worker == w) & (r.strata == kind) & (r.budget == 0.10)].z_inf.iloc[0]
            ax.axhline(zi, color=cl, lw=0.7, ls=":")
        now = r[(r.env == env) & (r.worker == w) & (r.budget == 0.10)].rarest_now.iloc[0]
        ax.axvline(now, color="#555555", lw=0.8)
        if i == 0 and j == 0:
            ax.text(now * 1.3, 0.97, "rarest type,\nlabels today", transform=ax.get_xaxis_transform(), fontsize=6.5,
                    color="#555555", va="top")
        ax.set_ylim(0.09, 0.21)
        ax.set_xscale("log")
        if i == 0: ax.set_title(env)
        if j == 0: ax.set_ylabel("Qwen" if w == "qwen" else "Llama")
        if i == 1: ax.set_xlabel("labeled decisions per type")
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=7, loc="upper center", ncol=4)
fig.supylabel("certified worst-type recall at a 10% budget", fontsize=8)
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(f"{OUT}/labels_needed.png", dpi=300)
