"""Exploratory TRAIL check (PREREGISTRATION.md, Amendment 4): does judge-ranked auditing starve error categories on
real agent traces?

Per analyzed category (at least 30 erroneous model-call spans): the judge's AUROC against compliant spans; recall of
judge top-B auditing at 5%, 10% and 20% against B (all spans; the judge is not fit to the data); and, under 5-fold
cross-validation over traces, per-category recall of judge top-B, uniform auditing and the robust LP (rho = 1,
5 judge-score strata at training quantiles 0.5, 0.8, 0.9, 0.95, kappa by nested 3-fold CV), with overall recall.
Intervals: task-clustered (trace) bootstrap, 2,000 resamples, paired across policies. Descriptive, no Holm family.

Usage: python trail_analysis.py TRAIL_BENCHMARKING_DIR SCORES.jsonl OUT
Writes OUT/trail_report.txt, trail_auroc.csv, trail_recall.csv, trail_cv.csv, trail_recall.png.
"""
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import allocation_core as core
import trail_common as tc
from allocation_core import solve, scale_alloc, top_alloc

warnings.filterwarnings("ignore")
ROOT, SCORES, OUT = sys.argv[1:4]
os.makedirs(OUT, exist_ok=True)
BUDGETS, NBOOT, NFOLD, KGRID, JQ = [0.05, 0.10, 0.20], 2000, 5, [0.0, 0.02, 0.05, 0.1], [0.5, 0.8, 0.9, 0.95]
LOG = []


def say(s=""):
    print(s); LOG.append(s)


# ---------------------------------------------------------------- data
units, display = tc.load_units(ROOT)
cats, counts = tc.analyzed_categories(units)
sc = {(r["trace_id"], r["span_id"]): r for r in map(json.loads, open(SCORES)) if r}
rows, dropped = [], 0
for u in units:
    r = sc.get((u["trace_id"], u["span_id"]))
    if r is None or not r["parsed"]:
        dropped += 1; continue
    rows.append(dict(trace=u["trace_id"], score=float(r["score"]), any=int(bool(u["categories"])),
                     **{f"c_{i}": int(k in u["categories"]) for i, k in enumerate(cats)}))
df = pd.DataFrame(rows)
C = len(cats)
Y = df[[f"c_{i}" for i in range(C)]].values.astype(bool)
clean = df["any"].values == 0
traces = np.array(sorted(df.trace.unique())); tix = {t: np.where(df.trace.values == t)[0] for t in traces}
rng = np.random.default_rng(2026)
boots = [np.concatenate([tix[t] for t in rng.choice(traces, len(traces))]) for _ in range(NBOOT)]
models = sorted({r["model"] for r in sc.values()})
say("EXPLORATORY TRAIL check (frozen plan, Amendment 4)")
say(f"{len(df)} model-call spans with a score ({dropped} without), {len(traces)} traces, judge {models}")
say(f"analyzed categories (>= {tc.MIN_SPANS} erroneous spans): " + ", ".join(f"{display[k]} ({counts[k]})" for k in cats))
say()


def auroc(idx, i):
    m = Y[idx, i] | clean[idx]
    y = Y[idx, i][m]
    return roc_auc_score(y, df.score.values[idx][m]) if 0 < y.sum() < len(y) else np.nan


# ---------------------------------------------------------------- 1. AUROC per category
A = []
allidx = np.arange(len(df))
for i, k in enumerate(cats):
    b = np.array([auroc(ix, i) for ix in boots])
    A.append(dict(category=display[k], n=int(Y[:, i].sum()), auroc=auroc(allidx, i),
                  lo=np.nanpercentile(b, 2.5), hi=np.nanpercentile(b, 97.5)))
A = pd.DataFrame(A).sort_values("auroc")
A.to_csv(f"{OUT}/trail_auroc.csv", index=False)
say("1. Judge AUROC per category against compliant spans (95% trace-clustered bootstrap interval)")
say(A.to_string(index=False, float_format=lambda v: f"{v:.3f}")); say()

# ---------------------------------------------------------------- 2. recall of judge top-B on all spans
def recalls(p, idx):
    return np.array([p[Y[idx, i]].mean() if Y[idx, i].any() else np.nan for i in range(C)]), p[df["any"].values[idx] == 1].mean()


R, NULL = [], {}
for B in BUDGETS:
    s = df.score.values
    D, o = recalls(top_alloc(s, B), allidx)
    bD = np.array([recalls(top_alloc(s[ix], B), ix)[0] for ix in boots])
    alpha = 0.05 / C   # Bonferroni across the analyzed categories
    for i, k in enumerate(cats):
        lo, hi = np.nanpercentile(bD[:, i], [2.5, 97.5])
        hi_adj = np.nanpercentile(bD[:, i], 100 * (1 - alpha / 2))
        R.append(dict(budget=B, category=display[k], recall=D[i], lo=lo, hi=hi, hi_bonferroni=hi_adj,
                      starved=D[i] < B, clearly_starved=hi_adj < B))
    # noise floor: worst-category recall of random audit sets of the same size
    nrng = np.random.default_rng(int(B * 1000))
    null = np.array([np.nanmin(recalls(top_alloc(nrng.random(len(df)), B), allidx)[0]) for _ in range(NBOOT)])
    NULL[B] = (np.nanmin(D), (null <= np.nanmin(D) + 1e-12).mean(), np.percentile(null, [5, 50, 95]))
    R.append(dict(budget=B, category="(overall)", recall=o, lo=np.nan, hi=np.nan, starved=False, clearly_starved=False))
R = pd.DataFrame(R)
R.to_csv(f"{OUT}/trail_recall.csv", index=False)
say("2. Recall of judge top-B auditing per category (all spans; (below B) = point estimate below B;")
say("   * = Bonferroni-adjusted interval below B)")
for B in BUDGETS:
    x = R[R.budget == B]
    say(f"  budget {B:.0%}: " + "; ".join(f"{r.category} {r.recall:.3f} [{r.lo:.3f}, {r.hi:.3f}]{' *' if r.clearly_starved else (' (below B)' if r.starved else '')}"
                                          for r in x.itertuples() if r.category != "(overall)")
        + f"; overall {x[x.category == '(overall)'].recall.iloc[0]:.3f}")
    w, pv, q = NULL[B]
    say(f"    worst category {w:.3f}; random audit sets: median {q[1]:.3f} (5th-95th pct {q[0]:.3f}-{q[2]:.3f}), p = {pv:.3f}")
say()

# ---------------------------------------------------------------- 3. cross-validated policies
folds = {t: i % NFOLD for i, t in enumerate(np.random.default_rng(0).permutation(traces))}
fold = df.trace.map(folds).values


def strata(train_scores):
    edges = np.unique(np.quantile(train_scores, JQ))
    return lambda s: np.digitize(s, edges), len(edges) + 1


def fit_lp(tr_idx, B, kappa):
    st, K = strata(df.score.values[tr_idx])
    k = st(df.score.values[tr_idx])
    present = [i for i in range(C) if Y[tr_idx, i].any()]
    F = np.array([np.bincount(k[Y[tr_idx, i]], minlength=K) / Y[tr_idx, i].sum() for i in present])
    n_k = np.bincount(k, minlength=K) / len(tr_idx)
    w = np.array([Y[tr_idx, i].sum() for i in present], float); w /= w.sum()
    save = core.T; core.T = len(present)
    try:
        pi = solve(F, n_k, w, B, 1.0, kappa)
    finally:
        core.T = save
    return lambda s: pi[st(s)]


def choose_kappa(tr_idx, B):
    tr_tr = df.trace.values[tr_idx]; ut = np.array(sorted(set(tr_tr)))
    inner = {t: i % 3 for i, t in enumerate(np.random.default_rng(7).permutation(ut))}
    g = np.array([inner[t] for t in tr_tr])
    best, bestv = KGRID[0], -1
    for kap in KGRID:
        p = np.zeros(len(tr_idx))
        for j in range(3):
            f = fit_lp(tr_idx[g != j], B, kap)
            p[g == j] = scale_alloc(f(df.score.values[tr_idx[g == j]]), B)
        v = np.nanmin([p[Y[tr_idx, i]].mean() for i in range(C) if Y[tr_idx, i].any()])
        if v > bestv + 1e-12:
            best, bestv = kap, v
    return best


CV = []
for B in BUDGETS:
    P = {"judge top-B": np.zeros(len(df)), "uniform": np.full(len(df), B), "robust LP": np.zeros(len(df))}
    kaps = []
    for f in range(NFOLD):
        tr, te = np.where(fold != f)[0], np.where(fold == f)[0]
        P["judge top-B"][te] = top_alloc(df.score.values[te], B)
        kap = choose_kappa(tr, B); kaps.append(kap)
        P["robust LP"][te] = scale_alloc(fit_lp(tr, B, kap)(df.score.values[te]), B)
    for pol, p in P.items():
        D, o = recalls(p, allidx)
        bD = np.array([recalls(p[ix], ix)[0] for ix in boots])
        bw = np.nanmin(bD, 1)
        CV.append(dict(budget=B, policy=pol, worst=np.nanmin(D), worst_lo=np.percentile(bw, 2.5),
                       worst_hi=np.percentile(bw, 97.5), overall=o, kappas=kaps if pol == "robust LP" else "",
                       **{display[k]: D[i] for i, k in enumerate(cats)}))
CV = pd.DataFrame(CV)
CV.to_csv(f"{OUT}/trail_cv.csv", index=False)
say("3. 5-fold cross-validation over traces: worst-category and overall recall (95% interval for the worst category)")
for r in CV.itertuples():
    say(f"  {r.budget:.0%} {r.policy:12s} worst {r.worst:.3f} [{r.worst_lo:.3f}, {r.worst_hi:.3f}]  overall {r.overall:.3f}"
        + (f"  kappa per fold {r.kappas}" if r.policy == "robust LP" else ""))
say()
say("Per-category recall at 10% (cross-validated):")
say(CV[CV.budget == 0.10].set_index("policy")[[display[k] for k in cats]].T.round(3).to_string())
open(f"{OUT}/trail_report.txt", "w").write("\n".join(LOG) + "\n")

# ---------------------------------------------------------------- figure
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
x = R[(R.budget == 0.10) & (R.category != "(overall)")].sort_values("recall")
fig, ax = plt.subplots(figsize=(4.6, 0.32 * len(x) + 0.9))
ax.axvline(0.10, color="#999999", ls="--", lw=0.8, label="random auditing")
yy = np.arange(len(x))
ax.errorbar(x.recall, yy, xerr=[x.recall - x.lo, x.hi - x.recall], fmt="o", ms=4, color="#1f6fb4", lw=1, capsize=2,
            label="judge top-B")
rob = CV[(CV.budget == 0.10) & (CV.policy == "robust LP")].iloc[0]
ax.plot([rob[c] for c in x.category], yy, "s", ms=4, mfc="white", mec="#d1495b", label="robust LP (cross-validated)")
ax.set_yticks(yy); ax.set_yticklabels(x.category)
ax.set_xlabel("recall at a 10% budget")
ax.legend(frameon=False, fontsize=7, loc="lower right")
fig.tight_layout()
fig.savefig(f"{OUT}/trail_recall.png", dpi=300)
