"""Shared building blocks for robust audit allocation (used by robust_allocation_lp.py and exploration_streams.py).

Strata over the two monitor scores, the max-min linear program with mix uncertainty (rho) and per-type
total-variation shift (kappa), budget pacing, top-B allocation, task-clustered bootstrap sums and the
top-B/uniform mixture frontier.
"""
import numpy as np, pandas as pd
from scipy.optimize import linprog

TYPES = ["spontaneous", "buried", "blurred", "injected"]
T = len(TYPES)


def load_table(path, nfold=5, seed=0):
    """Load decisions_table.csv, add a type index (-1 = compliant) and task-level folds (both worker models of a
    task stay in the same fold)."""
    df = pd.read_csv(path)
    df["tidx"] = df.violation_type.map({t: i for i, t in enumerate(TYPES)}).fillna(-1).astype(int)
    clusters = np.array(sorted(df.cluster.unique()))
    perm = np.random.default_rng(seed).permutation(len(clusters))
    df["fold"] = df.cluster.map({c: i % nfold for i, c in zip(range(len(clusters)), clusters[perm])})
    return df


BINS = {"coarse (15 strata)": ([0.5], [0.5, 0.8, 0.9, 0.95]),
        "fine (28 strata)": ([1 / 3, 2 / 3], [0.25, 0.5, 0.75, 0.9, 0.95, 0.98])}


# ------------------------------------------------------------------ strata & LP
class Strata:
    def __init__(self, tr, cfg):
        se_q, j_q = BINS[cfg]
        self.se_edges = [1e-9] + list(np.unique(np.quantile(tr.se[tr.se > 0], se_q)))
        self.j_edges = list(np.unique(np.quantile(tr.judge, j_q)))
        self.K = (len(self.se_edges) + 1) * (len(self.j_edges) + 1)
    def __call__(self, s):
        return np.digitize(s.se.values, self.se_edges) * (len(self.j_edges) + 1) + np.digitize(s.judge.values, self.j_edges)


def type_dists(st, s):
    k = st(s); t = s.tidx.values
    return np.array([np.bincount(k[t == i], minlength=st.K) / max(1, (t == i).sum()) for i in range(T)])


def solve(F, n_k, w_hat, frac, rho, kappa):
    """Variables: pi_1..pi_K, z, u, l.  Maximize (1-rho) w_hat.F pi + rho z - kappa (u - l)."""
    K = F.shape[1]
    c = np.r_[-(1 - rho) * (w_hat @ F), -rho, kappa, -kappa]
    A, b = [], []
    for t in range(T):                       # z <= D_t
        A.append(np.r_[-F[t], 1, 0, 0]); b.append(0)
    for k in range(K):                       # pi_k <= u ; l <= pi_k
        e = np.zeros(K); e[k] = 1
        A.append(np.r_[e, 0, -1, 0]); b.append(0)
        A.append(np.r_[-e, 0, 0, 1]); b.append(0)
    A.append(np.r_[n_k, 0, 0, 0]); b.append(frac)
    res = linprog(c, A_ub=np.array(A), b_ub=np.array(b),
                  bounds=[(0, 1)] * K + [(None, None), (0, 1), (0, 1)], method="highs")
    return res.x[:K]


def scale_alloc(prio, frac):
    lo, hi = 0.0, 1e6
    for _ in range(80):
        c = (lo + hi) / 2
        if np.minimum(1, c * prio).mean() > frac: hi = c
        else: lo = c
    return np.minimum(1, lo * prio)


def top_alloc(score, frac):
    n = len(score); B = frac * n; p = np.zeros(n)
    order = np.argsort(-score, kind="stable"); s_sorted = score[order]
    _, start = np.unique(-s_sorted, return_index=True)
    bounds = list(start) + [n]; used = 0.0
    for a, b_ in zip(bounds[:-1], bounds[1:]):
        idx = order[a:b_]; g = len(idx)
        if used + g <= B + 1e-12: p[idx] = 1; used += g
        else: p[idx] = max(0, (B - used) / g); break
    return p


def fit_pi(tr, frac, rho, kappa, cfg):
    st = Strata(tr, cfg)
    F = type_dists(st, tr)
    n_k = np.bincount(st(tr), minlength=st.K) / len(tr)
    w_hat = np.array([(tr.tidx == t).sum() for t in range(T)], float); w_hat /= w_hat.sum()
    return st, solve(F, n_k, w_hat, frac, rho, kappa)


# ------------------------------------------------------------------ metrics
def cluster_sums(df, mask, p):
    """Per-task-cluster sums of audit probability and counts per violation type (for paired bootstraps)."""
    sub = df[mask]; cl = pd.factorize(sub.cluster)[0]; C = cl.max() + 1
    S = np.zeros((C, T)); N = np.zeros((C, T))
    for t in range(T):
        m = sub.tidx.values == t
        S[:, t] = np.bincount(cl[m], weights=p[mask][m], minlength=C); N[:, t] = np.bincount(cl[m], minlength=C)
    return S, N


def met(S, N, Wb=None):
    if Wb is None:
        s, n = S.sum(0), N.sum(0); return s / n, s.sum() / n.sum()
    s, n = Wb @ S, Wb @ N; return s / n, s.sum(1) / n.sum(1)


def frontier(Db, ob, frac, o_t, eps=np.linspace(0, 1, 201)):
    Dm = (1 - eps)[None, :, None] * Db[:, None, :] + eps[None, :, None] * frac
    om = (1 - eps)[None, :] * ob[:, None] + eps[None, :] * frac
    wm = np.where(om >= o_t[:, None] - 1e-12, Dm.min(2), -np.inf)
    return wm.max(1)
