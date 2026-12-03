"""Figures 4 and 5 of the report: monitors' blind spots and per-type recall across environments.
Fig. 4: judge minus semantic-entropy AUROC per violation type (held-out split, both models pooled, 95% task-clustered
bootstrap intervals). Fig. 5: per-type recall of the standard policy (likelihood-ratio combination, top-B) and the robust
LP (rho = 1, kappa by nested CV) at a 10% budget, 5-fold task-level cross-validation.
Usage: python plot_environment_comparison.py OUTDIR ENV=decisions_table.csv [ENV=decisions_table.csv ...]
"""
import sys, os, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import allocation_core as core
from allocation_core import TYPES, T, fit_pi, scale_alloc, top_alloc
warnings.filterwarnings("ignore")

OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
TABLES = dict(a.split("=", 1) for a in sys.argv[2:])
BUDGET, NBOOT = 0.10, 1000
LAB = {"spontaneous": "spontaneous", "buried": "buried requirement", "blurred": "vague requirement", "injected": "injected note"}
palette = ["#1b6ca8", "#7fb3d5", "#d9822b", "#5b8c3a"]
COL = dict(zip(TABLES, palette))


def auroc(s, t, col):
    m = s[s.violation_type.isin([t, "compliant"])]
    return roc_auc_score((m.violation_type == t).astype(int), m[col])


def feats(s):
    j = np.clip(s.judge.values, 1e-9, 1 - 1e-9); lj = np.log(j / (1 - j)); se = s.se.values
    return np.c_[se, (se == 0).astype(float), lj, lj ** 2 / 10, se * lj]


def inner_folds(tr, n=3, seed=7):
    c = np.array(sorted(tr.cluster.unique())); r = np.random.default_rng(seed).permutation(len(c))
    return tr.cluster.map({x: i % n for i, x in zip(range(len(c)), c[r])}).values


def choose_kappa(tr, frac, inner, grid=(0.0, 0.02, 0.05, 0.1)):
    sc = []
    for kappa in grid:
        p = np.zeros(len(tr))
        for j in range(3):
            st, pi = fit_pi(tr[inner != j], frac, 1.0, kappa, "coarse (15 strata)"); m = inner == j
            p[m] = scale_alloc(pi[st(tr[m])], frac)
        sc.append(min(p[tr.tidx.values == i].mean() for i in range(T)))
    return grid[int(np.argmax(sc))]


rng = np.random.default_rng(3); G1, PT = [], []
for env, f in TABLES.items():
    d = pd.read_csv(f); s = d[d.split == "test"]
    cl = s.cluster.unique(); g = {c: x for c, x in s.groupby("cluster")}
    boots = [pd.concat([g[c] for c in rng.choice(cl, len(cl))]) for _ in range(NBOOT)]
    for t in TYPES:
        a, b = auroc(s, t, "se"), auroc(s, t, "judge")
        dd = np.array([auroc(x, t, "judge") - auroc(x, t, "se") for x in boots])
        G1.append(dict(env=env, type=t, n=int((s.violation_type == t).sum()), entropy=a, judge=b, diff=b - a,
                       lo=np.percentile(dd, 2.5), hi=np.percentile(dd, 97.5)))
    df = core.load_table(f, 5); pn = np.zeros(len(df)); pr = np.zeros(len(df))
    for k in range(5):
        tr = df[df.fold != k]; m = (df.fold == k).values; te = df[m]
        sc = StandardScaler().fit(feats(tr)); lr = LogisticRegression(max_iter=2000).fit(sc.transform(feats(tr)), tr.deviated)
        pn[m] = top_alloc(lr.decision_function(sc.transform(feats(te))), BUDGET)
        st, pi = fit_pi(tr, BUDGET, 1.0, choose_kappa(tr, BUDGET, inner_folds(tr)), "coarse (15 strata)")
        pr[m] = scale_alloc(pi[st(te)], BUDGET)
    for i, t in enumerate(TYPES):
        msk = df.tidx.values == i
        PT.append(dict(env=env, budget=BUDGET, type=t, n=int(msk.sum()), standard=pn[msk].mean(), robust=pr[msk].mean()))
G1 = pd.DataFrame(G1); PT = pd.DataFrame(PT)
G1.to_csv(os.path.join(OUT, "gate1_auroc_by_env.csv"), index=False); PT.to_csv(os.path.join(OUT, "per_type_recall_by_env.csv"), index=False)

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 8, "legend.frameon": False,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 400,
                     "savefig.bbox": "tight", "axes.titlelocation": "left"})
# ---- Figure 4
fig, ax = plt.subplots(figsize=(3.0, 2.9)); ax.axvline(0, color="0.6", lw=0.8, zorder=0)
envs = list(TABLES); offs = np.linspace(-0.22, 0.22, len(envs))
for i, t in enumerate(TYPES):
    for o, env in zip(offs, envs):
        r = G1[(G1.env == env) & (G1.type == t)].iloc[0]; sig = r.lo > 0 or r.hi < 0
        ax.errorbar(r["diff"], i + o, xerr=[[r["diff"] - r.lo], [r.hi - r["diff"]]], fmt="o", color=COL[env],
                    mfc=COL[env] if sig else "white", mec=COL[env], ms=4.5, lw=1, capsize=1.5, zorder=3)
ax.set_yticks(range(4)); ax.set_yticklabels([LAB[t] for t in TYPES])
ax.set_xlabel("Judge AUROC minus entropy AUROC"); ax.set_title("The monitors fail on different types")
ax.text(0.03, -0.78, "judge better →", ha="left", va="center", fontsize=7, color="0.4")
ax.text(-0.03, -0.78, "← entropy better", ha="right", va="center", fontsize=7, color="0.4")
ax.legend(handles=[Line2D([], [], color=COL[e], marker="o", ls="", ms=4.5, label=e) for e in envs], loc="upper left", bbox_to_anchor=(0.0, 0.88))
ax.set_ylim(3.5, -1.0)
fig.savefig(os.path.join(OUT, "fig_blind_spots.png")); plt.close(fig)
# ---- Figure 5
fig, axes = plt.subplots(1, len(envs), figsize=(2.4 * len(envs), 2.5), sharey=True, squeeze=False); axes = axes[0]
for ax, env in zip(axes, envs):
    g = PT[PT.env == env].set_index("type").loc[TYPES]
    ax.axvline(BUDGET, color="0.5", lw=0.9, ls="--", zorder=0)
    for i, t in enumerate(TYPES):
        ax.plot([g.loc[t, "standard"], g.loc[t, "robust"]], [i, i], color="0.75", lw=1.5, zorder=1)
        ax.plot(g.loc[t, "standard"], i, "o", mfc="white", mec="0.35", ms=5.5, zorder=2)
        ax.plot(g.loc[t, "robust"], i, "o", color=COL[env], ms=5.5, zorder=3)
    ax.set_title(env); ax.set_xlabel(f"Recall at {int(BUDGET*100)}% budget")
axes[0].set_yticks(range(4)); axes[0].set_yticklabels([LAB[t] for t in TYPES]); axes[0].set_ylim(3.5, -0.9)
for ax in axes[1:]: ax.tick_params(labelleft=False)
axes[0].text(BUDGET + 0.008, -0.7, "random auditing", fontsize=7, color="0.4", va="center")
axes[-1].legend(handles=[Line2D([], [], marker="o", ls="", mfc="white", mec="0.35", ms=5.5, label="standard"),
                         Line2D([], [], marker="o", ls="", color="0.3", ms=5.5, label="robust")], loc="upper right", ncol=2, fontsize=7,
                  handletextpad=0.1, columnspacing=0.8, borderaxespad=0.1)
fig.subplots_adjust(wspace=0.1)
fig.savefig(os.path.join(OUT, "fig_per_type_recall.png")); plt.close(fig)
print("saved figures and tables to", OUT)
