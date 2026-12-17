"""Summary of WP6 (PREREGISTRATION.md Section 6.4, Amendment 3).

Usage: python wp6_summary.py OUT hotel=TABLE restaurant=TABLE errands=TABLE   (reads OUT/wp6_rows.csv, writes OUT/wp6_report.txt, wp6_pooled.csv, wp6_curves.png)
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from allocation_core import TYPES

OUT = sys.argv[1]
d = pd.read_csv(f"{OUT}/wp6_rows.csv")
KEY = ["env", "worker", "label_frac", "draw", "budget", "policy"]
ENVS, WORKERS = ["hotel", "restaurant", "errands"], ["qwen", "llama"]
POL = ["standard", "robust LP (CV)", "robust LP (kappa_t)"]
lines = []
say = lines.append


def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1, run)
    return adj


# pooled over folds: per draw, per-type recall = sum of audit probabilities / count over the 5 held-out folds
g = d.groupby(KEY)
pool = g[[f"sum_{t}" for t in TYPES] + [f"cnt_{t}" for t in TYPES]].sum().reset_index()
for t in TYPES:
    pool[f"recall_{t}"] = pool[f"sum_{t}"] / pool[f"cnt_{t}"].replace(0, np.nan)
pool["worst"] = pool[[f"recall_{t}" for t in TYPES]].min(axis=1)
pool.to_csv(f"{OUT}/wp6_pooled.csv", index=False)

say("WP6: calibration from few labels (RQ7). Frozen plan Section 6.4 with Amendment 3.\n")

k = d[d.policy == "robust LP (kappa_t)"].copy()
k["covered"] = k.worst >= k.bound - 1e-9
k["cov_scaled"] = k.worst >= np.minimum(1, k.scale) * k.bound - 1e-9
say("Primary 1, coverage of the kappa_t rule's certified bound at a 10% budget (share of 100 fold-draw events)")
say("(secondary: bound times min(1, c) after rescaling; uniform = share of fits whose allocation is uniform)\n")
k10 = k[k.budget == 0.10]
cov = k10.groupby(["env", "worker", "label_frac"]).agg(coverage=("covered", "mean"), coverage_scaled=("cov_scaled", "mean"),
                                                       bound=("bound", "mean"), uniform=("spread", lambda s: (s < 1e-9).mean()))
say(cov.round(3).to_string()); say("")
say(f"All budgets: coverage {k.covered.mean():.3f}, scaled {k.cov_scaled.mean():.3f}, "
    f"share of fits that are uniform {(k.spread < 1e-9).mean():.3f}\n")

say("Primary 2, worst-type recall of the kappa_t rule minus robust LP (CV), 10% budget, 20 paired draws per row")
say("(pooled over the 5 held-out folds; z = mean / SD over draws; at 100% labels, where draws do not vary, a")
say(" task-clustered paired bootstrap with 2,000 resamples, as Section 7 prescribes for fixed data; Holm over 30 rows)\n")
p10 = pool[pool.budget == 0.10].set_index(["env", "worker", "label_frac", "draw", "policy"]).worst.unstack("policy")
rows = []
for (env, w, f), x in p10.groupby(level=[0, 1, 2]):
    diff = (x["robust LP (kappa_t)"] - x["robust LP (CV)"]).values
    sd = diff.std(ddof=1); zv = diff.mean() / sd if sd > 0 else np.nan
    rows.append(dict(env=env, worker=w, label_frac=f, kappa_t=x["robust LP (kappa_t)"].mean(),
                     cv=x["robust LP (CV)"].mean(), standard=x["standard"].mean(), diff=diff.mean(),
                     lo=np.percentile(diff, 2.5), hi=np.percentile(diff, 97.5), z=zv,
                     p=2 * norm.sf(abs(zv)) if np.isfinite(zv) else 1.0))
r = pd.DataFrame(rows)
# At 100% labels every draw is the same, so the over-draw test is undefined; as Section 7 prescribes for fixed data,
# use a task-clustered paired bootstrap (2,000 resamples) of the held-out allocations, refit here (needs the tables).
TABLES = dict(a.split("=", 1) for a in sys.argv[2:])
if TABLES:
    import mix_resampling as mr, selection_common as sc
    from allocation_core import Strata, type_dists, T
    from wp6_limited_labels import kappa_t, solve_kt, scale_c
    for (env, w), idx in r[r.label_frac == 1.0].groupby(["env", "worker"]).groups.items():
        df = mr.load(TABLES[env], w); parts = []
        for kf in sorted(df.fold.unique()):
            tr, te = df[df.fold != kf], df[df.fold == kf]
            n_t = np.array([(tr.tidx == i).sum() for i in range(T)])
            st = Strata(tr, "coarse (15 strata)"); F = type_dists(st, tr); F[n_t == 0] = 1.0 / st.K
            n_k = np.bincount(st(tr), minlength=st.K) / len(tr)
            pi_t, _ = solve_kt(F, n_k, 0.10, kappa_t(n_t)); p_kt, _ = scale_c(pi_t[st(te)], 0.10)
            kcv = sc.choose_kappa(tr, 0.10, sc.inner_folds(tr)); st2, pi = sc.fit_pi(tr, 0.10, 1.0, kcv)
            p_cv, _ = scale_c(pi[st2(te)], 0.10)
            parts.append(pd.DataFrame(dict(cluster=te.cluster.values, t=te.tidx.values, a=p_kt, b=p_cv)))
        x = pd.concat(parts); x = x[x.t >= 0]
        cl = np.array(sorted(x.cluster.unique())); ci = {c: i for i, c in enumerate(cl)}
        S = np.zeros((len(cl), T, 3))
        for c_, t_, a_, b_ in zip(x.cluster.map(ci), x.t, x.a, x.b):
            S[c_, t_] += (a_, b_, 1)
        def worst_diff(Sb):
            tot = Sb.sum(0); ok = tot[:, 2] > 0
            return np.min(tot[ok, 0] / tot[ok, 2]) - np.min(tot[ok, 1] / tot[ok, 2])
        rng = np.random.default_rng(2026)
        bs = np.array([worst_diff(S[rng.integers(0, len(cl), len(cl))]) for _ in range(2000)])
        i0 = idx[0]
        r.loc[i0, ["diff", "lo", "hi", "z"]] = [worst_diff(S), *np.percentile(bs, [2.5, 97.5]), np.nan]
        r.loc[i0, "p"] = min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))
else:
    print("note: pass env=TABLE arguments to test the 100% rows by cluster bootstrap")
r["p_holm"] = holm(r.p.values)
r["env"] = pd.Categorical(r.env, ENVS); r["worker"] = pd.Categorical(r.worker, WORKERS)
r = r.sort_values(["env", "worker", "label_frac"])
say(r.to_string(index=False, float_format=lambda v: f"{v:.3f}")); say("")
r.to_csv(f"{OUT}/wp6_primary.csv", index=False)

say("Secondary: mean kappa_t per type by label fraction (all cells, 10% budget)")
say(k10.groupby(["env", "worker", "label_frac"])[[f"kappa_{t}" for t in TYPES]].mean().round(3).to_string()); say("")
say("Secondary: worst-type recall by policy, all budgets (mean over draws, pooled folds)")
say(pool.groupby(["budget", "env", "worker", "label_frac", "policy"]).worst.mean().unstack("policy")[POL]
    .round(3).to_string()); say("")
say("Secondary: realized audit rate before rescaling, as a multiple of the budget")
rr = d[d.policy != "standard"].assign(mult=lambda x: x.raw_rate / x.budget)
say(rr.groupby(["policy", "label_frac"]).mult.describe()[["mean", "min", "25%", "75%", "max"]].round(2).to_string())
open(f"{OUT}/wp6_report.txt", "w").write("\n".join(lines) + "\n")
print("\n".join(lines[:60]))

# figure: worst-type recall against label fraction, 10% budget
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.2), sharex=True, sharey=True)
col = {"standard": "#7f7f7f", "robust LP (CV)": "#1f6fb4", "robust LP (kappa_t)": "#d1495b"}
lab = {"standard": "standard", "robust LP (CV)": "robust LP, κ by CV", "robust LP (kappa_t)": "robust LP, per-type κ_t"}
fr = sorted(d.label_frac.unique())
for i, w in enumerate(WORKERS):
    for j, env in enumerate(ENVS):
        ax = axes[i, j]
        ax.axhline(0.10, color="#bbbbbb", lw=0.8, ls="--", label="random auditing", zorder=0)
        for pol in POL:
            x = pool[(pool.budget == 0.10) & (pool.env == env) & (pool.worker == w) & (pool.policy == pol)]
            s = x.groupby("label_frac").worst
            m, lo, hi = s.mean(), s.quantile(0.025), s.quantile(0.975)
            ax.fill_between(np.log10(m.index * 100), lo, hi, color=col[pol], alpha=0.15, lw=0)
            ax.plot(np.log10(m.index * 100), m, "-o", ms=3, lw=1.2, color=col[pol], label=lab[pol])
        ax.set_xticks(np.log10([5, 10, 25, 50, 100])); ax.set_xticklabels(["5", "10", "25", "50", "100"])
        if i == 0: ax.set_title(env)
        if j == 0: ax.set_ylabel(f"{'Qwen' if w == 'qwen' else 'Llama'}\nworst-type recall at 10%")
        if i == 1: ax.set_xlabel("training labels used (%)")
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=7, loc="upper center", ncol=4)
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(f"{OUT}/wp6_curves.png", dpi=300)
