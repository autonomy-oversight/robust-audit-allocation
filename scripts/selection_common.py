"""Shared pieces for the selection analyses of the analysis-plan amendments (cv_selection_regret.py,
limited_label_selection.py): standard policy, robust LP with kappa by inner CV, nominal LP, type-balanced ranking and
the tuned LR/uniform mixture (both as in cv_policies_gate2.py), and the inner-CV estimates the selection rules use."""
import os
import numpy as np
import allocation_core as core
from allocation_core import TYPES, T, Strata, type_dists, solve, scale_alloc, top_alloc

KGRID = [0.0, 0.02, 0.05, 0.1]
CAND = ["uniform", "standard", "robust LP", "nominal LP", "type-balanced", "tuned mixture"]

_src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "cv_policies_gate2.py")).read()
_ns = {}
exec("import itertools\nimport numpy as np\nfrom sklearn.linear_model import LogisticRegression\n"
     "from sklearn.preprocessing import StandardScaler\nfrom scipy.optimize import linprog\n"
     "TYPES = " + repr(TYPES) + "\n" + _src[_src.index("def top_alloc"):_src.index("POLICIES = [")], _ns)
fit_policies, allocate = _ns["fit_policies"], _ns["allocate"]


def feats(s):
    j = np.clip(s.judge.values, 1e-9, 1 - 1e-9); lj = np.log(j / (1 - j)); se = s.se.values
    return np.c_[se, (se == 0).astype(float), lj, lj ** 2 / 10, se * lj]


def nominal_fit(tr):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(feats(tr)); lr = LogisticRegression(max_iter=2000).fit(sc.transform(feats(tr)), tr.deviated)
    return lambda s, frac: top_alloc(lr.decision_function(sc.transform(feats(s))), frac)


def fit_pi(tr, frac, rho, kappa, cfg="coarse (15 strata)"):
    """allocation_core.fit_pi restricted to the violation types present in tr (needed for small audit samples)."""
    st = Strata(tr, cfg)
    F = type_dists(st, tr)
    present = np.array([(tr.tidx == t).any() for t in range(T)])
    n_k = np.bincount(st(tr), minlength=st.K) / len(tr)
    w_hat = np.array([(tr.tidx == t).sum() for t in range(T)], float); w_hat /= max(w_hat.sum(), 1)
    if present.all():
        return st, solve(F, n_k, w_hat, frac, rho, kappa)
    saveT = core.T; core.T = int(present.sum())
    try:
        pi = solve(F[present], n_k, w_hat[present], frac, rho, kappa)
    finally:
        core.T = saveT
    return st, pi


def inner_folds(tr, n=3, seed=7):
    cl = np.array(sorted(tr.cluster.unique())); r = np.random.default_rng(seed).permutation(len(cl))
    return tr.cluster.map({c: i % n for i, c in zip(range(len(cl)), cl[r])}).values


def worst_present(p, t):
    vals = [p[t == i].mean() for i in range(T) if (t == i).any()]
    return min(vals) if vals else np.nan


def choose_kappa(tr, frac, inner):
    scores = []
    for kappa in KGRID:
        p = np.zeros(len(tr))
        for j in range(3):
            st, pi = fit_pi(tr[inner != j], frac, 1.0, kappa)
            m = inner == j; p[m] = scale_alloc(pi[st(tr[m])], frac)
        scores.append(worst_present(p, tr.tidx.values))
    return KGRID[int(np.nanargmax(scores))]


def inner_oof(tr, frac, kap, inner):
    """Out-of-fold audit probabilities on the training rows for the standard and robust policies (inner CV)."""
    p_oof = np.zeros(len(tr)); r_oof = np.zeros(len(tr))
    for j in range(3):
        mj = inner == j
        p_oof[mj] = nominal_fit(tr[inner != j])(tr[mj], frac)
        st_j, pi_j = fit_pi(tr[inner != j], frac, 1.0, kap); r_oof[mj] = scale_alloc(pi_j[st_j(tr[mj])], frac)
    return p_oof, r_oof


def estimates(p_oof, r_oof, t):
    """Stage 1 and stage 2 inputs from out-of-fold probabilities on (a subset of) training rows."""
    viol = t >= 0
    est, est_r = worst_present(p_oof, t), worst_present(r_oof, t)
    if not viol.any() or np.isnan(est):
        return np.nan, np.nan, np.nan
    return est, est_r - est, p_oof[viol].mean() - r_oof[viol].mean()


def decide(est, gain, cost, frac, lam):
    starved = (not np.isnan(est)) and est < frac
    ok = (not np.isnan(gain)) and gain - lam * cost > 0
    return {"stage 1": starved, "two-stage": starved and ok, "utility-only": ok}
