"""WP6, calibration from few labels (RQ7), as frozen in PREREGISTRATION.md (Section 6.4, Amendment 3).

For each worker and environment, in each of the 5 outer folds, a fraction f in {0.05, 0.10, 0.25, 0.50, 1.00} of the
training decisions is drawn uniformly without replacement (20 draws). Strata, the standard policy and both robust LPs
are fit on the drawn decisions only:
  - standard: logistic regression on both scores, top-B on the held-out fold;
  - robust LP (CV): rho = 1, kappa in {0, .02, .05, .1} by nested 3-fold CV on the drawn decisions;
  - robust LP (kappa_t): maximize z s.t. z <= F_hat_t . pi - kappa_t (u - l) for every type t, with
    kappa_t = min(1, sqrt((K ln 2 + ln(|T| / delta)) / (2 n_t))), K = 15, delta = 0.05; its optimal z is the
    certified bound.
LP allocations are rescaled to the budget on the held-out fold (factor c, capped at 1 per decision).

Usage:
  python wp6_limited_labels.py OUT hotel=TABLE restaurant=TABLE errands=TABLE [--draws 20] [--jobs 2]
Writes OUT/wp6_rows.csv: one row per cell, label fraction, draw, fold, budget and policy, with the per-type audited
sums and counts on the held-out fold (so folds can be pooled per draw), per-fold recalls, and for the kappa_t rule the
certified bound z, the rescaling factor c, kappa_t and n_t. Each (cell, fraction, draw) is checkpointed under
OUT/parts, so a restarted run resumes with identical results.
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.optimize import linprog

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mix_resampling as mr
import selection_common as sc
from allocation_core import TYPES, T, Strata, type_dists, top_alloc

FRACS = [0.05, 0.10, 0.25, 0.50, 1.00]
BUDGETS = [0.05, 0.10, 0.20]
K_BOUND, DELTA = 15, 0.05
ENV_ID = {"hotel": 0, "restaurant": 1, "errands": 2}
WORKER_ID = {"qwen": 0, "llama": 1}


def kappa_t(n_t):
    n_t = np.asarray(n_t, float)
    with np.errstate(divide="ignore"):
        k = np.sqrt((K_BOUND * np.log(2) + np.log(T / DELTA)) / (2 * n_t))
    return np.minimum(1.0, np.where(n_t > 0, k, 1.0))


def solve_kt(F, n_k, frac, kap):
    """Variables pi_1..pi_K, z, u, l. Maximize z s.t. z <= F_t pi - kap_t (u - l), l <= pi_k <= u, n_k . pi <= frac."""
    K = F.shape[1]
    c = np.r_[np.zeros(K), -1, 0, 0]
    A, b = [], []
    for t in range(T):
        A.append(np.r_[-F[t], 1, kap[t], -kap[t]]); b.append(0)
    for k in range(K):
        e = np.zeros(K); e[k] = 1
        A.append(np.r_[e, 0, -1, 0]); b.append(0)
        A.append(np.r_[-e, 0, 0, 1]); b.append(0)
    A.append(np.r_[n_k, 0, 0, 0]); b.append(frac)
    res = linprog(c, A_ub=np.array(A), b_ub=np.array(b),
                  bounds=[(0, 1)] * K + [(None, None), (0, 1), (0, 1)], method="highs")
    assert res.status == 0, res.message
    return res.x[:K], res.x[K]


def scale_c(prio, frac):
    """Same bisection as allocation_core.scale_alloc, also returning the factor c."""
    lo, hi = 0.0, 1e6
    for _ in range(80):
        c = (lo + hi) / 2
        if np.minimum(1, c * prio).mean() > frac: hi = c
        else: lo = c
    return np.minimum(1, lo * prio), lo


def fold_stats(t, p):
    D = mr.recalls(t, p)
    return dict(worst=np.nanmin(D), **{f"recall_{TYPES[i]}": D[i] for i in range(T)},
                **{f"sum_{TYPES[i]}": p[t == i].sum() for i in range(T)},
                **{f"cnt_{TYPES[i]}": int((t == i).sum()) for i in range(T)})


def job(a):
    env, path, worker, draws, seed, outdir = a
    df = mr.load(path, worker)
    folds = sorted(df.fold.unique())
    out, t0 = [], time.time()
    for frac_l in FRACS:
        for j in range(draws):
            part = f"{outdir}/parts/{env}_{worker}"; os.makedirs(part, exist_ok=True)
            ckpt = f"{part}/f{int(round(frac_l * 100)):03d}_d{j:02d}.csv"
            if os.path.exists(ckpt):
                out.extend(pd.read_csv(ckpt).to_dict("records")); continue
            rows = []
            for k in folds:
                tr = df[df.fold != k]; te = df[df.fold == k]; t_te = te.tidx.values
                rng = np.random.default_rng([seed, ENV_ID[env], WORKER_ID[worker], int(round(frac_l * 100)), j, int(k)])
                s = tr.iloc[np.sort(rng.choice(len(tr), int(round(frac_l * len(tr))), replace=False))]
                n_t = np.array([(s.tidx == i).sum() for i in range(T)])
                base = dict(env=env, worker=worker, label_frac=frac_l, draw=j, fold=int(k), n_labels=len(s),
                            **{f"n_{TYPES[i]}": int(n_t[i]) for i in range(T)})
                std = mr.fit_standard(s); s_te = std(te)
                st = Strata(s, "coarse (15 strata)"); st_te = st(te)
                F = type_dists(st, s)
                F[n_t == 0] = 1.0 / st.K
                n_k = np.bincount(st(s), minlength=st.K) / len(s)
                kap = kappa_t(n_t)
                for bud in BUDGETS:
                    rows.append(dict(base, budget=bud, policy="standard", **fold_stats(t_te, top_alloc(s_te, bud))))
                    kcv = sc.choose_kappa(s, bud, sc.inner_folds(s))
                    st2, pi = sc.fit_pi(s, bud, 1.0, kcv)
                    raw = pi[st2(te)]; p, c = scale_c(raw, bud)
                    rows.append(dict(base, budget=bud, policy="robust LP (CV)", kappa_cv=kcv, raw_rate=raw.mean(),
                                     scale=c, **fold_stats(t_te, p)))
                    pi_t, z = solve_kt(F, n_k, bud, kap)
                    raw = pi_t[st_te]; p, c = scale_c(raw, bud)
                    rows.append(dict(base, budget=bud, policy="robust LP (kappa_t)", bound=z, raw_rate=raw.mean(),
                                     scale=c, spread=pi_t.max() - pi_t.min(),
                                     **{f"kappa_{TYPES[i]}": kap[i] for i in range(T)}, **fold_stats(t_te, p)))
            pd.DataFrame(rows).to_csv(ckpt + ".tmp", index=False); os.replace(ckpt + ".tmp", ckpt)
            out.extend(rows)
        print(f"{env} {worker}: label fraction {frac_l} done after {time.time() - t0:.0f} s", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("tables", nargs="+", help="env=path")
    ap.add_argument("--draws", type=int, default=20)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--seed", type=int, default=20261217)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    tasks = [(env, path, w, args.draws, args.seed, args.out) for env, path in (s.split("=", 1) for s in args.tables)
             for w in ["qwen", "llama"]]
    with Pool(args.jobs) as pool:
        res = pool.map(job, tasks, chunksize=1)
    pd.DataFrame([r for rows in res for r in rows]).to_csv(f"{args.out}/wp6_rows.csv", index=False)
    print("done:", args.out)


if __name__ == "__main__":
    main()
