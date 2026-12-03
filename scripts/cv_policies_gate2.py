"""Task-level cross-validation of audit policies, first Gate 2 test and violation-mix sweep (project week 2).
Input: decisions_table.csv produced by feasibility_check.py.  Usage: python cv_policies_gate2.py <decisions_table.csv> <outdir>
"""
import sys, os, json, itertools
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from scipy.optimize import linprog

TABLE, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
SEED = 0
NBOOT = 2000
NFOLD = 5
TYPES = ["spontaneous", "buried", "blurred", "injected"]
BUDGETS = [0.05, 0.10, 0.20]
df = pd.read_csv(TABLE)
df["tidx"] = df.violation_type.map({t: i for i, t in enumerate(TYPES)}).fillna(-1).astype(int)

# folds by task cluster (a task appears for both worker models; both copies stay in the same fold)
clusters = np.array(sorted(df.cluster.unique()))
rng = np.random.default_rng(SEED)
perm = rng.permutation(len(clusters))
fold_of = {c: i % NFOLD for i, c in zip(range(len(clusters)), clusters[perm])}
df["fold"] = df.cluster.map(fold_of)

LOG = []
def out(s=""):
    print(s); LOG.append(s)


# ----------------------------------------------------------------- allocation primitives
def top_alloc(score, frac, w=None):
    """Audit the highest scores until a budget of frac * total weight; ties share the remainder equally."""
    n = len(score)
    w = np.ones(n) if w is None else w
    B = frac * w.sum()
    p = np.zeros(n)
    order = np.argsort(-score, kind="stable")
    s_sorted = score[order]
    # group equal scores
    _, start = np.unique(-s_sorted, return_index=True)
    bounds = list(start) + [n]
    used = 0.0
    for a, b in zip(bounds[:-1], bounds[1:]):
        idx = order[a:b]
        gw = w[idx].sum()
        if used + gw <= B + 1e-12:
            p[idx] = 1.0; used += gw
        else:
            p[idx] = max(0.0, (B - used) / gw); break
    return p


def scale_alloc(prio, frac, w=None):
    """Rescale stratum audit probabilities so the expected spend equals the budget exactly."""
    w = np.ones(len(prio)) if w is None else w
    lo, hi = 0.0, 1e6
    for _ in range(80):
        c = (lo + hi) / 2
        if (np.minimum(1, c * prio) * w).sum() > frac * w.sum(): hi = c
        else: lo = c
    return np.minimum(1, lo * prio)


def recalls(tidx, p):
    D = np.array([p[tidx == t].mean() if (tidx == t).any() else np.nan for t in range(len(TYPES))])
    return D


# ----------------------------------------------------------------- features & models
def feats(s):
    j = np.clip(s.judge.values, 1e-9, 1 - 1e-9)
    lj = np.log(j / (1 - j))
    se = s.se.values
    return np.c_[se, (se == 0).astype(float), lj, lj ** 2 / 10, se * lj]


SIMPLEX = [np.array(v) / 10 for v in itertools.product(range(11), repeat=4) if sum(v) == 10]
EPS_GRID = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]


def fit_policies(tr, frac):
    """Fit every policy on training rows; return dict name -> (kind, scorer, eps)."""
    X = feats(tr); sc = StandardScaler().fit(X)
    y_bin = tr.deviated.values
    lr = LogisticRegression(max_iter=2000).fit(sc.transform(X), y_bin)
    y_mc = tr.tidx.values + 1  # 0 = compliant
    mn = LogisticRegression(max_iter=4000, C=1.0).fit(sc.transform(X), y_mc)
    prior = np.array([(y_mc == k).mean() for k in range(1, len(TYPES) + 1)])

    def type_ratios(s):
        P = mn.predict_proba(sc.transform(feats(s)))  # columns 0..T
        return P[:, 1:] / prior  # per-type likelihood-ratio proxy

    # choose lambda (type weights) and exploration share on training data for max worst-type recall
    R_tr = type_ratios(tr); t_tr = tr.tidx.values
    best = (-1, -1, None, 0.0)
    for lam in SIMPLEX:
        base = top_alloc(R_tr @ lam, frac)
        for eps in EPS_GRID:
            p = eps * frac + (1 - eps) * base
            D = recalls(t_tr, p)
            key = (round(np.nanmin(D), 6), round(p[t_tr >= 0].mean(), 6))
            if key > best[:2]:
                best = (key[0], key[1], lam, eps)
    lam_star, eps_star = best[2], best[3]

    # LR + uniform hybrid tuned on training data for worst-type recall
    base_lr = top_alloc(lr.decision_function(sc.transform(X)), frac)
    hb = max(np.linspace(0, 1, 21), key=lambda e: (round(np.nanmin(recalls(t_tr, e * frac + (1 - e) * base_lr)), 6), -e))

    # LP over strata (max-min type recall)
    se_edges = [1e-9] + list(np.unique(np.quantile(tr.se[tr.se > 0], [0.5])))
    j_edges = list(np.unique(np.quantile(tr.judge, [0.5, 0.8, 0.9, 0.95])))
    K = (len(se_edges) + 1) * (len(j_edges) + 1)
    def strat(s):
        return np.digitize(s.se.values, se_edges) * (len(j_edges) + 1) + np.digitize(s.judge.values, j_edges)
    k = strat(tr)
    n_k = np.bincount(k, minlength=K) / len(tr)
    F = np.array([np.bincount(k[t_tr == t], minlength=K) / max(1, (t_tr == t).sum()) for t in range(len(TYPES))])
    res = linprog(np.r_[np.zeros(K), -1.0],
                  A_ub=np.vstack([np.c_[-F, np.ones(len(TYPES))], np.r_[n_k, 0.0][None]]),
                  b_ub=np.r_[np.zeros(len(TYPES)), frac], bounds=[(0, 1)] * K + [(None, None)], method="highs")
    pi = res.x[:K]

    return {
        "uniform": ("rank", lambda s: np.zeros(len(s)), 1.0),
        "SE top-B": ("rank", lambda s: s.se.values, 0.0),
        "judge top-B": ("rank", lambda s: s.judge.values, 0.0),
        "LR combination": ("rank", lambda s: lr.decision_function(sc.transform(feats(s))), 0.0),
        "tuned hybrid": ("rank", lambda s: lr.decision_function(sc.transform(feats(s))), hb),
        "LP strata": ("scale", lambda s: pi[strat(s)], 0.0),
        "type-balanced": ("rank", lambda s: type_ratios(s) @ lam_star, eps_star),
    }, dict(lam=lam_star.tolist(), eps=eps_star, hybrid_eps=hb)


def allocate(kind, score, eps, frac, w=None):
    if kind == "scale":
        return scale_alloc(score, frac, w)
    return eps * frac + (1 - eps) * top_alloc(score, frac, w)


POLICIES = ["uniform", "SE top-B", "judge top-B", "LR combination", "tuned hybrid", "LP strata", "type-balanced"]


# ----------------------------------------------------------------- cross-validated runs
def run_cv(train_sel, test_sel, label):
    """train_sel/test_sel: boolean masks over df for model selection; folds keep tasks disjoint."""
    alloc = {(f, pol): np.full(len(df), np.nan) for f in BUDGETS for pol in POLICIES}
    scores = {(f, pol): np.full(len(df), np.nan) for f in BUDGETS for pol in POLICIES}
    meta = []
    for frac in BUDGETS:
        for k in range(NFOLD):
            tr = df[train_sel & (df.fold != k)]
            te_mask = (test_sel & (df.fold == k)).values
            te = df[te_mask]
            pols, info = fit_policies(tr, frac)
            meta.append(dict(setting=label, budget=frac, fold=k, **info))
            for name, (kind, scorer, eps) in pols.items():
                s = scorer(te)
                alloc[(frac, name)][te_mask] = allocate(kind, s, eps, frac)
                scores[(frac, name)][te_mask] = s
    return alloc, scores, meta, pols


# ----------------------------------------------------------------- bootstrap helpers
def cluster_sums(mask, p):
    """Per-cluster sums of audit probability and counts per type (for paired bootstrap)."""
    sub = df[mask]
    cl_idx = pd.factorize(sub.cluster)[0]
    C = cl_idx.max() + 1
    S = np.zeros((C, len(TYPES))); N = np.zeros((C, len(TYPES)))
    for t in range(len(TYPES)):
        m = (sub.tidx.values == t)
        S[:, t] = np.bincount(cl_idx[m], weights=p[mask][m], minlength=C)
        N[:, t] = np.bincount(cl_idx[m], minlength=C)
    return S, N


def boot_weights(C, B, rs):
    return rs.multinomial(C, np.ones(C) / C, size=B).astype(float)  # B x C cluster multiplicities


def metrics_from(S, N, Wb=None):
    if Wb is None:
        s, n = S.sum(0), N.sum(0)
        D = s / n
        return D, s.sum() / n.sum()
    s, n = Wb @ S, Wb @ N
    D = s / n
    return D, s.sum(1) / n.sum(1)


def frontier_worst(Db, ob, frac, o_target, eps=np.linspace(0, 1, 201)):
    """Max worst-type recall of mixtures (1-e)*base + e*uniform whose overall recall >= o_target.
    Db: (..., T) per-type recall of base; ob: (...) overall recall of base. Vectorized over leading dims."""
    Dm = (1 - eps)[None, :, None] * Db[:, None, :] + eps[None, :, None] * frac
    om = (1 - eps)[None, :] * ob[:, None] + eps[None, :] * frac
    wm = Dm.min(2)
    wm = np.where(om >= o_target[:, None] - 1e-12, wm, -np.inf)
    return wm.max(1)


# ================================================================= MAIN
results = []
gate = []
lam_meta = []
SETTINGS = {
    "pooled (both models)": (np.ones(len(df), bool), np.ones(len(df), bool)),
    "Qwen only": ((df.model == "qwen").values, (df.model == "qwen").values),
    "Llama only": ((df.model == "llama").values, (df.model == "llama").values),
    "train Qwen -> deploy Llama": ((df.model == "qwen").values, (df.model == "llama").values),
    "train Llama -> deploy Qwen": ((df.model == "llama").values, (df.model == "qwen").values),
}
ALLOC = {}
rs = np.random.default_rng(1)
for label, (trs, tes) in SETTINGS.items():
    alloc, scores, meta, _ = run_cv(pd.Series(trs, index=df.index), pd.Series(tes, index=df.index), label)
    ALLOC[label] = (alloc, scores, tes)
    lam_meta += meta
    counts = {t: int(((df.tidx == i) & tes).sum()) for i, t in enumerate(TYPES)}
    out("=" * 96)
    out(f"{label}: {int(tes.sum())} decisions, violations per type {counts}  (5-fold task-level CV)")
    out("=" * 96)
    out(f"  {'budget':>6s} {'policy':16s} {'overall':>8s} " + " ".join(f"{t:>11s}" for t in TYPES) + f" {'worst-type [95% CI]':>22s}")
    Cn = None
    for frac in BUDGETS:
        SN = {pol: cluster_sums(tes, alloc[(frac, pol)]) for pol in POLICIES}
        C = SN["uniform"][0].shape[0]
        Wb = boot_weights(C, NBOOT, rs)
        for pol in POLICIES:
            S, N = SN[pol]
            D, o = metrics_from(S, N)
            Db, ob = metrics_from(S, N, Wb)
            wb = np.nanmin(Db, 1)
            lo, hi = np.percentile(wb, [2.5, 97.5])
            results.append(dict(setting=label, budget=frac, policy=pol, overall=o, worst=np.nanmin(D),
                                worst_lo=lo, worst_hi=hi, **{t: D[i] for i, t in enumerate(TYPES)}))
            out(f"  {int(frac*100):>5d}% {pol:16s} {o:8.3f} " + " ".join(f"{d:11.3f}" for d in D) +
                f"   {np.nanmin(D):.3f} [{lo:.3f}, {hi:.3f}]")
        # ---------------- Gate 2: robust policy vs mixture frontier at matched overall recall (paired)
        for rob in ["type-balanced", "LP strata"]:
            S, N = SN[rob]
            D_r, o_r = metrics_from(S, N); Db_r, ob_r = metrics_from(S, N, Wb)
            def comp(Dr_w, or_, boot):
                # if the robust policy's overall recall exceeds every mixture's, compare at the highest reachable
                # overall recall (the robust policy then dominates that frontier point on both axes)
                obs = []
                for base in ["SE top-B", "judge top-B", "LR combination"]:
                    Sb, Nb = SN[base]
                    obs.append(metrics_from(Sb, Nb, Wb)[1] if boot else np.array([metrics_from(Sb, Nb)[1]]))
                or_ = np.minimum(np.atleast_1d(or_), np.maximum(np.max(obs, axis=0), frac))
                best = None
                for base in ["SE top-B", "judge top-B", "LR combination"]:
                    Sb, Nb = SN[base]
                    if boot:
                        Db_b, ob_b = metrics_from(Sb, Nb, Wb)
                    else:
                        Db_b, ob_b = metrics_from(Sb, Nb); Db_b, ob_b = Db_b[None], np.array([ob_b])
                    fw = frontier_worst(Db_b, ob_b, frac, np.atleast_1d(or_))
                    best = fw if best is None else np.maximum(best, fw)
                return best
            W0 = comp(None, o_r, False)[0]
            delta = np.nanmin(D_r) - W0
            Wbs = comp(None, ob_r, True)
            db = np.nanmin(Db_r, 1) - Wbs
            db = db[np.isfinite(db)]
            lo, hi = np.percentile(db, [2.5, 97.5])
            pval = (db <= 0).mean()
            gate.append(dict(setting=label, budget=frac, robust=rob, robust_worst=np.nanmin(D_r), robust_overall=o_r,
                             frontier_worst_at_same_overall=W0, delta=delta, lo=lo, hi=hi, p_one_sided=pval))
    out("")

res = pd.DataFrame(results); res.to_csv(os.path.join(OUT, "cv_recall.csv"), index=False)
g = pd.DataFrame(gate); g.to_csv(os.path.join(OUT, "gate2_test.csv"), index=False)
out("=" * 96)
out("GATE 2 TEST: worst-type recall of robust policy minus best top-B/uniform mixture (bases: SE, judge, LR)")
out("at the same or higher overall recall. Paired task-clustered bootstrap, 2000 resamples.")
out("=" * 96)
for _, r in g.iterrows():
    out(f"  {r.setting:28s} {int(r.budget*100):>3d}%  {r.robust:14s} worst {r.robust_worst:.3f} (overall {r.robust_overall:.3f})"
        f" | frontier {r.frontier_worst_at_same_overall:.3f} | delta {r.delta:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]  P(delta<=0)={r.p_one_sided:.3f}")

# chosen type weights
lm = pd.DataFrame(lam_meta)
out("")
out("Chosen type weights (spontaneous, buried, blurred, injected) and exploration share, pooled setting, by budget:")
for frac in BUDGETS:
    sub = lm[(lm.setting == "pooled (both models)") & (lm.budget == frac)]
    L = np.array(sub.lam.tolist())
    out(f"  {int(frac*100):>3d}%: mean weights {np.round(L.mean(0), 2).tolist()}, exploration {sub.eps.tolist()}, "
        f"LR-hybrid exploration {sub.hybrid_eps.round(2).tolist()}")
lm.to_csv(os.path.join(OUT, "chosen_parameters.csv"), index=False)

# ----------------------------------------------------------------- RQ1: injected-share sweep (pooled CV scores)
alloc, scores, tes = ALLOC["pooled (both models)"]
out("")
out("=" * 96)
out("RQ1 MIX SWEEP (pooled CV): overall recall when the injected share of violations is reweighted;")
out("violation prevalence and the relative mix of the other three types held fixed. Policies are not refitted.")
out("=" * 96)
sweep = []
shares = np.round(np.linspace(0, 1, 11), 2)
pols_fit_cache = {}
for frac in BUDGETS:
    for sh in shares:
        for pol in POLICIES:
            num = np.zeros(len(TYPES)); den = np.zeros(len(TYPES))
            for k in range(NFOLD):
                m = (df.fold == k).values
                sub = df[m]; t = sub.tidx.values
                nv = (t >= 0).sum()
                n_inj = (t == 3).sum(); n_oth = ((t >= 0) & (t != 3)).sum()
                w = np.ones(len(sub))
                w[t == 3] = sh * nv / max(n_inj, 1)
                w[(t >= 0) & (t != 3)] = (1 - sh) * nv / max(n_oth, 1)
                s = scores[(frac, pol)][m]
                # recover policy kind/eps from the pooled fit meta: uniform eps=1, hybrid/type-balanced eps from meta
                meta = lm[(lm.setting == "pooled (both models)") & (lm.budget == frac) & (lm.fold == k)].iloc[0]
                kind, eps = ("scale", 0.0) if pol == "LP strata" else ("rank", {"uniform": 1.0, "tuned hybrid": meta.hybrid_eps,
                                                                               "type-balanced": meta.eps}.get(pol, 0.0))
                p = allocate(kind, s, eps, frac, w)
                for ti in range(len(TYPES)):
                    mm = t == ti
                    num[ti] += (p[mm] * w[mm]).sum(); den[ti] += w[mm].sum()
            D = num / np.where(den > 0, den, np.nan)
            share_vec = den / den.sum()
            overall = np.nansum(D * share_vec)
            sweep.append(dict(budget=frac, injected_share=sh, policy=pol, overall=overall, worst=np.nanmin(D)))
sw = pd.DataFrame(sweep); sw.to_csv(os.path.join(OUT, "mix_sweep.csv"), index=False)
for frac in [0.10, 0.20]:
    out(f"\n  budget {int(frac*100)}%   overall recall by injected share")
    piv = sw[sw.budget == frac].pivot(index="policy", columns="injected_share", values="overall").loc[POLICIES]
    out(piv.round(2).to_string())
open(os.path.join(OUT, "cv_policies_report.txt"), "w").write("\n".join(LOG))
