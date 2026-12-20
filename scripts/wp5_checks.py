"""WP5 (PREREGISTRATION.md Section 6.4): numerical checks of the theory section, on the existing decisions tables.

1. Cluster structure per type: labeled decisions n_t, task clusters holding at least one, the largest number per
   cluster, and the effective sample size n_eff = n_t^2 / sum_c m_c^2 used by the cluster-robust radius.
2. Vertex structure of fitted LPs (all environments, workers, budgets): with kappa = 0, the number of fractional strata
   (Proposition 1: at most |T|); with kappa > 0 and with the per-type radius, the number of strata whose probability is
   not one of 0, 1, min pi, max pi (Proposition 2: at most |T|).
3. Coverage of the two radii by simulation: the full table of each environment and worker is treated as the
   population; task clusters are drawn with replacement (a share f of the clusters, 2,000 repetitions), each type's
   stratum distribution is estimated on the drawn decisions with the full-data strata, and the event
   "TV(F_hat_t, F_t) <= kappa_t for every type" is recorded for the i.i.d. radius and the cluster-robust radius.

Usage: python wp5_checks.py OUT hotel=TABLE restaurant=TABLE errands=TABLE
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mix_resampling as mr
from allocation_core import TYPES, T, Strata, type_dists, solve
from wp6_limited_labels import solve_kt

OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
TABLES = dict(a.split("=", 1) for a in sys.argv[2:])
K, DELTA, BUDGETS, REPS, TOL = 15, 0.05, [0.05, 0.10, 0.20], 2000, 1e-7
LOG = []


def say(s=""):
    print(s); LOG.append(s)


def kappa_iid(n):
    n = np.asarray(n, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.minimum(1, np.where(n > 0, np.sqrt((K * np.log(2) + np.log(T / DELTA)) / (2 * n)), 1))


def kappa_cluster(neff):
    neff = np.asarray(neff, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.minimum(1, np.where(neff > 0, 0.5 * (np.sqrt(K / neff) + np.sqrt(2 * np.log(T / DELTA) / neff)), 1))


def n_eff(m):
    m = np.asarray(m, float); m = m[m > 0]
    return m.sum() ** 2 / (m ** 2).sum() if len(m) else 0.0


clu, vert, cov = [], [], []
for env, path in TABLES.items():
    for w in ["qwen", "llama"]:
        df = mr.load(path, w)
        st = Strata(df, "coarse (15 strata)"); k_all = st(df); t_all = df.tidx.values
        # 1. cluster structure
        for i, t in enumerate(TYPES):
            m = df[df.tidx == i].groupby("cluster").size()
            clu.append(dict(env=env, worker=w, type=t, n=int(m.sum()), clusters=len(m), max_per_cluster=int(m.max()),
                            n_eff=n_eff(m.values), kappa_iid=float(kappa_iid(m.sum())),
                            kappa_cluster=float(kappa_cluster(n_eff(m.values)))))
        # 2. vertex structure on full-data fits
        F = type_dists(st, df); n_k = np.bincount(k_all, minlength=st.K) / len(df)
        w_hat = np.array([(t_all == i).sum() for i in range(T)], float); w_hat /= w_hat.sum()
        n_t = np.array([(t_all == i).sum() for i in range(T)])
        for B in BUDGETS:
            for kap in [0.0, 0.02, 0.05, 0.1]:
                pi = solve(F, n_k, w_hat, B, 1.0, kap)
                if kap == 0:
                    off = int(((pi > TOL) & (pi < 1 - TOL)).sum())
                else:
                    lv = np.array([0, 1, pi.min(), pi.max()])
                    off = int((np.abs(pi[:, None] - lv[None]) > TOL).all(1).sum())
                vert.append(dict(env=env, worker=w, budget=B, rule=f"kappa={kap}", exceptions=off, bound=T))
            pi, z = solve_kt(F, n_k, B, kappa_iid(n_t))
            lv = np.array([0, 1, pi.min(), pi.max()])
            vert.append(dict(env=env, worker=w, budget=B, rule="per-type radius", exceptions=int(
                (np.abs(pi[:, None] - lv[None]) > TOL).all(1).sum()), bound=T))
        # 3. coverage by cluster resampling
        cl = df.cluster.values; ucl = np.unique(cl); idx = {c: np.where(cl == c)[0] for c in ucl}
        rng = np.random.default_rng([2026, len(env), len(w)])
        for f in [0.1, 0.25, 0.5, 1.0]:
            ncl = max(1, int(round(f * len(ucl))))
            hit_i = hit_c = 0; tv_max = []; ratio_i = []; ratio_c = []
            for _ in range(REPS):
                rows = np.concatenate([idx[c] for c in rng.choice(ucl, ncl, replace=True)])
                k, t, c = k_all[rows], t_all[rows], cl[rows]
                ok_i = ok_c = True; tvs = []
                for i in range(T):
                    mk = t == i; n = mk.sum()
                    if n == 0:
                        tvs.append(np.nan); continue
                    Fh = np.bincount(k[mk], minlength=st.K) / n
                    tv = 0.5 * np.abs(Fh - F[i]).sum(); tvs.append(tv)
                    ki = kappa_iid(n); kc = kappa_cluster(n_eff(pd.Series(c[mk]).value_counts().values))
                    ok_i &= tv <= ki; ok_c &= tv <= kc
                    ratio_i.append(tv / ki); ratio_c.append(tv / kc)
                hit_i += ok_i; hit_c += ok_c; tv_max.append(np.nanmax(tvs))
            cov.append(dict(env=env, worker=w, cluster_share=f, clusters=ncl, coverage_iid=hit_i / REPS,
                            coverage_cluster=hit_c / REPS, mean_max_tv=np.mean(tv_max),
                            mean_tv_over_kappa_iid=np.mean(ratio_i), mean_tv_over_kappa_cluster=np.mean(ratio_c)))

clu, vert, cov = pd.DataFrame(clu), pd.DataFrame(vert), pd.DataFrame(cov)
clu.to_csv(f"{OUT}/cluster_structure.csv", index=False)
vert.to_csv(f"{OUT}/vertex_structure.csv", index=False)
cov.to_csv(f"{OUT}/coverage.csv", index=False)
pd.set_option("display.width", 200)
say("WP5 numerical checks (frozen plan Section 6.4; Proposition numbers as in the theory section)\n")
say("1. Labeled decisions per type and their task clusters (per worker); radii at delta = 0.05, K = 15")
say(clu.to_string(index=False, float_format=lambda v: f"{v:.3f}")); say()
say("2. Vertex structure: strata outside {0, 1} (kappa = 0) or outside {0, 1, min, max} (kappa > 0, per-type radius)")
say(f"   fits: {len(vert)}; largest count {vert.exceptions.max()} (bound |T| = {T}); "
    f"fits violating the bound: {(vert.exceptions > vert.bound).sum()}")
say(vert.groupby("rule").exceptions.describe()[["count", "mean", "max"]].to_string()); say()
say("3. Simulated coverage of 'TV <= kappa_t for every type' (target at least 0.95), cluster resampling, 2,000 reps")
say(cov.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
open(f"{OUT}/wp5_checks_report.txt", "w").write("\n".join(LOG) + "\n")
