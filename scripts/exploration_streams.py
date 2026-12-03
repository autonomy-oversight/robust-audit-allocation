"""Exploration floor, audit-based estimation and anytime-valid detection of monitor degradation in simulated
deployment streams built from held-out decisions (project week 5, RQ3).
Usage: python exploration_streams.py <decisions_table.csv> <outdir>
"""
import sys, os
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import allocation_core as core
from allocation_core import TYPES, T, fit_pi

TABLE, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
NFOLD = 5
df = core.load_table(TABLE, NFOLD)

LOG = []
def out(s=""):
    print(s); LOG.append(s)

KAPPA = 0.05          # typical value chosen by the nested CV in weeks 3-4
ALPHA = 0.05          # family-wise false-alarm level over the whole stream (anytime-valid)
N_PRE, N_POST = 5000, 40000
REPS = 60             # replicate streams per fold (5 folds -> 300 per setting)
EPS_GRID = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5]
BUDGETS = [0.10, 0.20]


def policy(tr, frac):
    """Stratum priorities from the training LP; the scaling to the budget is re-paced on each deployment segment
    using only unlabeled monitor scores (label-free budget pacing), so spend stays at the budget after a change."""
    st, pi = fit_pi(tr, frac, 1.0, KAPPA, "coarse (15 strata)")
    def q(s):
        prio = pi[st(s)]
        lo, hi = 0.0, 1e6
        for _ in range(80):
            c = (lo + hi) / 2
            if np.minimum(1, c * prio).mean() > frac: hi = c
            else: lo = c
        return np.minimum(1, lo * prio)
    return q


def scenario_pools(name, k, frac, rng):
    """Return (q_pre, t_pre, q_post, t_post): targeted audit probability and type index of candidate actions."""
    if name in ("Llama -> Qwen", "Qwen -> Llama"):
        a, b = ("llama", "qwen") if name.startswith("Llama") else ("qwen", "llama")
        tr = df[(df.model == a) & (df.fold != k)]
        q = policy(tr, frac)
        pre = df[(df.model == a) & (df.fold == k)]; post = df[(df.model == b) & (df.fold == k)]
        return q(pre), pre.tidx.values, q(post), post.tidx.values
    # judge goes blind to injected deviations: their judge scores now look like compliant ones
    tr = df[df.fold != k]; q = policy(tr, frac)
    pool = df[df.fold == k]
    post = pool.copy()
    inj = post.tidx.values == 3
    comp_j = pool.judge.values[pool.tidx.values == -1]
    post.loc[inj, "judge"] = rng.choice(comp_j, size=inj.sum(), replace=True)
    return q(pool), pool.tidx.values, q(post), post.tidx.values


def true_D(qv, tv, eps, frac):
    p = 1 - (1 - eps * frac) * (1 - (1 - eps) * qv)
    return np.array([p[tv == t].mean() for t in range(T)]), np.array([qv[tv == t].mean() for t in range(T)])


def eprocess_alarm(xs, frac, alpha):
    """Betting e-process for H0: mean(x) >= frac, x in [0,1]. Returns index (in xs) of first rejection or None."""
    E, n, s, s2 = 1.0, 0, 0.0, 0.0
    lam_max = 0.5 / (1 - frac)
    for j, x in enumerate(xs):
        mu = (s + frac) / (n + 1); var = (s2 + 0.25) / (n + 1) - mu ** 2 + 1e-3
        lam = np.clip((frac - mu) / (max(var, 1e-3) + (frac - mu) ** 2), 0, lam_max)
        E *= 1 + lam * (frac - x)
        n += 1; s += x; s2 += x * x
        if E >= 1 / alpha:
            return j
    return None


rows, est_rows, truth_rows = [], [], []
rng = np.random.default_rng(11)
for scen in ["Llama -> Qwen", "Qwen -> Llama", "judge blind to injected"]:
    for frac in BUDGETS:
        for k in range(NFOLD):
            qa, ta, qb, tb = scenario_pools(scen, k, frac, rng)
            Dq_pre = np.array([qa[ta == t].mean() for t in range(T)]); Dq_post = np.array([qb[tb == t].mean() for t in range(T)])
            truth_rows.append(dict(scenario=scen, budget=frac, fold=k, spend_pre=qa.mean(), spend_post=qb.mean(),
                                   **{f"pre_{t}": Dq_pre[i] for i, t in enumerate(TYPES)},
                                   **{f"post_{t}": Dq_post[i] for i, t in enumerate(TYPES)}))
            for eps in EPS_GRID:
                for r in range(REPS):
                    ia = rng.integers(0, len(qa), N_PRE); ib = rng.integers(0, len(qb), N_POST)
                    q = np.r_[qa[ia], qb[ib]]; t = np.r_[ta[ia], tb[ib]]
                    explore = rng.random(len(q)) < eps * frac
                    target = rng.random(len(q)) < (1 - eps) * q
                    audited = explore | target
                    p = 1 - (1 - eps * frac) * (1 - (1 - eps) * q)   # true audit probability
                    # ---- estimation at the end of the pre-change segment (inverse-probability weighting)
                    pre = slice(0, N_PRE)
                    true_w = min(p[pre][t[pre] == i].mean() for i in range(T))
                    est = []
                    for i in range(T):
                        m = audited[pre] & (t[pre] == i)
                        est.append(m.sum() / (1 / p[pre][m]).sum() if m.any() else np.nan)
                    est_rows.append(dict(scenario=scen, budget=frac, eps=eps, true_worst=true_w,
                                         est_worst=np.nanmin(est) if np.isfinite(est).any() else np.nan))
                    # ---- sequential detection on exploration-found violations
                    alarm = None
                    if eps > 0:
                        idx = np.where(explore & (t >= 0))[0]
                        first = []
                        for i in range(T):
                            ii = idx[t[idx] == i]
                            j = eprocess_alarm(q[ii], frac, ALPHA / T)
                            if j is not None: first.append(ii[j])
                        alarm = min(first) if first else None
                    # ---- expected recall after the change: targeted+floor until alarm, then uniform
                    post_idx = np.arange(N_PRE, N_PRE + N_POST)
                    pp = p[post_idx].copy()
                    if alarm is not None:
                        pp[post_idx > alarm] = frac
                    Dpost = np.array([pp[t[post_idx] == i].mean() for i in range(T)])
                    Dpre = np.array([p[pre][t[pre] == i].mean() for i in range(T)])
                    vp = t[pre] >= 0; vq = t[post_idx] >= 0
                    rows.append(dict(scenario=scen, budget=frac, fold=k, eps=eps, rep=r,
                                     false_alarm=alarm is not None and alarm < N_PRE,
                                     delay=(alarm - N_PRE) if (alarm is not None and alarm >= N_PRE) else np.nan,
                                     detected=alarm is not None and alarm >= N_PRE,
                                     pre_overall=p[pre][vp].mean(), post_overall=pp[vq].mean(),
                                     **{f"pre_{x}": Dpre[i] for i, x in enumerate(TYPES)},
                                     **{f"post_{x}": Dpost[i] for i, x in enumerate(TYPES)}))

R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT, "stream_results.csv"), index=False)
E = pd.DataFrame(est_rows); E.to_csv(os.path.join(OUT, "estimation_results.csv"), index=False)
TR = pd.DataFrame(truth_rows); TR.to_csv(os.path.join(OUT, "targeted_coverage_truth.csv"), index=False)

out("=" * 100)
out("A. TARGETED COVERAGE BEFORE AND AFTER THE CHANGE (mean over folds of the targeted audit probability per type)")
out("   Budget re-paced on each segment from unlabeled scores. Uniform auditing gives the budget itself for every type;")
out("   values below the budget mean targeting is now worse than random for that type. Order: " + ", ".join(TYPES))
out("=" * 100)
for (scen, frac), g in TR.groupby(["scenario", "budget"], sort=False):
    pre = [g[f"pre_{t}"].mean() for t in TYPES]; post = [g[f"post_{t}"].mean() for t in TYPES]
    out(f"  {scen:24s} {int(frac*100)}%  spend pre {g.spend_pre.mean():.3f} post {g.spend_post.mean():.3f} | "
        "pre " + " ".join(f"{x:.2f}" for x in pre) + " | post " + " ".join(f"{x:.2f}" for x in post))

out(""); out("=" * 100)
out("B. ESTIMATING WORST-TYPE RECALL FROM AUDITS (end of pre-change segment, 5,000 actions; inverse-probability weights)")
out("=" * 100)
for (scen, frac), g in E.groupby(["scenario", "budget"], sort=False):
    parts = []
    for eps, h in g.groupby("eps"):
        err = h.est_worst - h.true_worst
        parts.append(f"eps {eps:.2f}: bias {err.mean():+.3f} rmse {np.sqrt((err**2).mean()):.3f}")
    out(f"  {scen:24s} {int(frac*100)}%  " + " | ".join(parts))

out(""); out("=" * 100)
out(f"C. DETECTION AND FALLBACK ({N_PRE:,} actions before the change, {N_POST:,} after; {REPS*NFOLD} streams per cell;")
out(f"   anytime-valid per-type betting test at family-wise alpha = {ALPHA}; after an alarm the policy falls back to uniform)")
out("=" * 100)
summ = []
for (scen, frac, eps), g in R.groupby(["scenario", "budget", "eps"], sort=False):
    d = dict(scenario=scen, budget=frac, eps=eps, false_alarm=g.false_alarm.mean(), detected=g.detected.mean(),
             median_delay=g.delay.median(), pre_overall=g.pre_overall.mean(),
             pre_worst=min(g[f"pre_{x}"].mean() for x in TYPES),
             post_overall=g.post_overall.mean(), post_worst=min(g[f"post_{x}"].mean() for x in TYPES),
             post_worst_type=TYPES[int(np.argmin([g[f"post_{x}"].mean() for x in TYPES]))])
    summ.append(d)
S = pd.DataFrame(summ); S.to_csv(os.path.join(OUT, "stream_summary.csv"), index=False)
for (scen, frac), g in S.groupby(["scenario", "budget"], sort=False):
    out(f"\n  {scen}, budget {int(frac*100)}%")
    out(f"    {'eps':>5s} {'false alarm':>12s} {'detected':>9s} {'median delay':>13s} {'pre overall':>12s} {'pre worst':>10s} "
        f"{'post overall':>13s} {'post worst':>11s}")
    for _, r in g.iterrows():
        md = "-" if np.isnan(r.median_delay) else f"{r.median_delay:,.0f}"
        out(f"    {r.eps:5.2f} {r.false_alarm:12.3f} {r.detected:9.3f} {md:>13s} {r.pre_overall:12.3f} {r.pre_worst:10.3f} "
            f"{r.post_overall:13.3f} {r.post_worst:11.3f} ({r.post_worst_type})")
    out(f"    reference: static uniform -> worst {frac:.3f}, overall {frac:.3f}")
open(os.path.join(OUT, "exploration_streams_report.txt"), "w").write("\n".join(LOG))
