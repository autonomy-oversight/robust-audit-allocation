"""Violation-mix resampling and cross-validated policy evaluation, shared by the TMLR-extension experiments
(PREREGISTRATION.md, Section 5 and Amendment 2).

One draw = a task-cluster bootstrap within each fold, then, for each target injected-note share, a rebalancing of the
violations within each fold: compliant decisions kept, total violations V kept, injected notes set to round(s * V),
the rest split among the other three types in their observed proportions for this worker and environment. A type's
target count is drawn without replacement up to the available count and with replacement beyond it.

Policies (as in the workshop paper): uniform; standard (logistic regression on both scores, top-B); tuned mixture
(standard + uniform, mixing weight tuned on training rows for worst-type recall); robust LP (rho = 1, kappa by inner
3-fold CV); nominal LP (rho = 0); oracle LP (robust LP fit on training folds rebalanced to the deployment share).
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import allocation_core as core
from allocation_core import TYPES, T, scale_alloc, top_alloc
import selection_common as sc

INJ = TYPES.index("injected")
OTHERS = [t for t in range(T) if t != INJ]
COLS = ["se", "judge", "tidx", "deviated", "cluster", "fold"]


def observed_props(df):
    """Observed proportions of the non-injected types among this worker's non-injected violations."""
    c = np.array([(df.tidx.values == t).sum() for t in OTHERS], float)
    return c / c.sum()


def cluster_index(df):
    """fold -> (cluster ids, list of row-index arrays per cluster)."""
    out = {}
    for f in sorted(df.fold.unique()):
        sub = df[df.fold == f]
        ids = np.array(sorted(sub.cluster.unique()))
        pos = {c: np.flatnonzero((df.fold.values == f) & (df.cluster.values == c)) for c in ids}
        out[f] = (ids, pos)
    return out


def boot(cidx, rng):
    """Task-cluster bootstrap within each fold: fold -> row indices (duplicates kept)."""
    res = {}
    for f, (ids, pos) in cidx.items():
        pick = rng.choice(ids, size=len(ids), replace=True)
        res[f] = np.concatenate([pos[c] for c in pick])
    return res


def targets(V, share, props):
    """Integer counts per type summing to V: injected = round(share * V), the rest by largest remainder."""
    n = np.zeros(T, int)
    n[INJ] = int(round(share * V))
    rest = V - n[INJ]
    raw = rest * props
    base = np.floor(raw).astype(int)
    order = np.argsort(-(raw - base), kind="stable")
    base[order[:rest - base.sum()]] += 1
    for j, t in enumerate(OTHERS):
        n[t] = base[j]
    return n


def rebalance(rows, tidx, share, props, rng):
    """rows: row indices of one fold of one draw. Returns (new row indices, # drawn with replacement, # missing)."""
    tid = tidx[rows]
    keep = [rows[tid < 0]]
    V = int((tid >= 0).sum())
    n = targets(V, share, props)
    replaced = missing = 0
    for t in range(T):
        pool = rows[tid == t]
        if n[t] == 0:
            continue
        if len(pool) == 0:
            missing += n[t]
            continue
        if n[t] <= len(pool):
            keep.append(rng.choice(pool, size=n[t], replace=False))
        else:
            keep.append(pool)
            keep.append(rng.choice(pool, size=n[t] - len(pool), replace=True))
            replaced += n[t] - len(pool)
    return np.concatenate(keep), replaced, missing


# ------------------------------------------------------------------ policies
def fit_standard(tr):
    X = sc.feats(tr)
    scaler = StandardScaler().fit(X)
    lr = LogisticRegression(max_iter=2000).fit(scaler.transform(X), tr.deviated.values)
    return lambda s: lr.decision_function(scaler.transform(sc.feats(s)))


def recalls(t, p):
    return np.array([p[t == i].mean() if (t == i).any() else np.nan for i in range(T)])


def tuned_eps(t_tr, base_tr, frac):
    return max(np.linspace(0, 1, 21),
               key=lambda e: (round(np.nanmin(recalls(t_tr, e * frac + (1 - e) * base_tr)), 6), -e))


def lp_alloc(tr, te, frac, rho, kappa=None):
    if kappa is None:
        kappa = sc.choose_kappa(tr, frac, sc.inner_folds(tr))
    st, pi = sc.fit_pi(tr, frac, rho, kappa)
    return scale_alloc(pi[st(te)], frac), kappa


def summarize(t, p):
    """Metrics of one policy over all evaluation rows of a draw."""
    D = recalls(t, p)
    viol = t >= 0
    tot = p[viol].sum()
    share = np.array([p[t == i].sum() / tot if tot > 0 else np.nan for i in range(T)])
    return dict(worst=np.nanmin(D), overall=p[viol].mean(), disparity=np.nanmax(D) - np.nanmin(D),
                **{f"recall_{TYPES[i]}": D[i] for i in range(T)},
                **{f"share_{TYPES[i]}": share[i] for i in range(T)})


def cv_draw(df, folds_train, folds_eval, folds_oracle, budgets, policies):
    """5-fold CV inside one draw. folds_train / folds_eval / folds_oracle: fold -> row indices of df (rebalanced to
    the calibration share, the deployment share, and the deployment share for the oracle's training rows).
    Returns {(budget, policy): (t, p, extra)} over all evaluation rows."""
    out = {(b, pol): ([], [], []) for b in budgets for pol in policies}
    fs = sorted(folds_eval)
    for k in fs:
        tr = df.iloc[np.concatenate([folds_train[f] for f in fs if f != k])]
        te = df.iloc[folds_eval[k]]
        t_te = te.tidx.values
        std = fit_standard(tr) if {"standard", "tuned mixture"} & set(policies) else None
        s_tr = std(tr) if std else None
        s_te = std(te) if std else None
        tro = None
        if "oracle LP" in policies:
            tro = df.iloc[np.concatenate([folds_oracle[f] for f in fs if f != k])]
        for b in budgets:
            for pol in policies:
                extra = np.nan
                if pol == "uniform":
                    p = np.full(len(te), b)
                elif pol == "standard":
                    p = top_alloc(s_te, b)
                elif pol == "tuned mixture":
                    e = tuned_eps(tr.tidx.values, top_alloc(s_tr, b), b)
                    p = e * b + (1 - e) * top_alloc(s_te, b); extra = e
                elif pol == "robust LP":
                    p, extra = lp_alloc(tr, te, b, 1.0)
                elif pol == "nominal LP":
                    p, _ = lp_alloc(tr, te, b, 0.0, kappa=0.0)
                elif pol == "oracle LP":
                    p, extra = lp_alloc(tro, te, b, 1.0)
                else:
                    raise ValueError(pol)
                out[(b, pol)][0].append(t_te); out[(b, pol)][1].append(p); out[(b, pol)][2].append(extra)
    return {key: (np.concatenate(v[0]), np.concatenate(v[1]), v[2]) for key, v in out.items()}


def raw_rate(df, folds_train, folds_eval, budget):
    """Realized audit rate of the robust LP before rescaling (budget compliance under shift), pooled over folds."""
    fs = sorted(folds_eval); tot = n = 0.0
    for k in fs:
        tr = df.iloc[np.concatenate([folds_train[f] for f in fs if f != k])]
        te = df.iloc[folds_eval[k]]
        kappa = sc.choose_kappa(tr, budget, sc.inner_folds(tr))
        st, pi = sc.fit_pi(tr, budget, 1.0, kappa)
        tot += pi[st(te)].sum(); n += len(te)
    return tot / n


def load(path, worker):
    df = core.load_table(path)
    return df[df.model == worker][COLS].reset_index(drop=True)
