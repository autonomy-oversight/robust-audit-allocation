"""WP3, calibration-to-deployment shift in the violation mix (RQ5), as frozen in PREREGISTRATION.md (Section 6.2,
Amendment 2).

For each worker and environment, training folds rebalanced to calibration share c in {0.2, 0.35, 0.5, 0.65, 0.8},
the held-out fold rebalanced to deployment share d in {0.1, ..., 0.9}; 5-fold CV inside each draw; 50 draws.
Policies: uniform, standard, tuned mixture, nominal LP (rho = 0), robust LP (rho = 1, kappa by inner CV), oracle LP
(robust LP fit on training folds rebalanced to d). Policies fit on the calibration share are fit once per (fold, c)
and evaluated at every d; the oracle is fit once per (fold, d).

Usage:
  python wp3_deployment_shift.py OUT hotel=TABLE restaurant=TABLE errands=TABLE [--draws 50] [--jobs 2]
Writes OUT/wp3_draws.csv: one row per worker, environment, draw, c, d, budget and policy, with worst-type recall,
overall recall, per-type recall and (LP policies) the realized audit rate before rescaling.
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mix_resampling as mr
import selection_common as sc
from allocation_core import TYPES, T, scale_alloc, top_alloc

CAL = [0.2, 0.35, 0.5, 0.65, 0.8]
DEP = [round(0.1 * i, 1) for i in range(1, 10)]
BUDGETS = [0.05, 0.10, 0.20]
ENV_ID = {"hotel": 0, "restaurant": 1, "errands": 2}
WORKER_ID = {"qwen": 0, "llama": 1, "qwen14b": 2, "haiku": 3}   # new ids leave existing streams unchanged


def lp_fit(tr, frac, rho):
    kappa = sc.choose_kappa(tr, frac, sc.inner_folds(tr)) if rho == 1.0 else 0.0
    st, pi = sc.fit_pi(tr, frac, rho, kappa)
    return st, pi


def job(a):
    env, path, worker, draws, seed, outdir = a
    part = f"{outdir}/parts/{env}_{worker}"
    os.makedirs(part, exist_ok=True)
    df = mr.load(path, worker)
    props = mr.observed_props(df)
    cidx = mr.cluster_index(df)
    tidx = df.tidx.values
    shares = sorted(set(CAL) | set(DEP))
    out = []
    t0 = time.time()
    for b in range(draws):
        ckpt = f"{part}/draw{b:03d}.csv"
        if os.path.exists(ckpt):   # each draw has its own seeded streams, so resuming gives the same results
            out.extend(pd.read_csv(ckpt).to_dict("records"))
            continue
        n0 = len(out)
        bt = mr.boot(cidx, np.random.default_rng([seed, ENV_ID[env], WORKER_ID[worker], b]))
        reb = {}
        for s in shares:   # every share rebalanced from the same resampled tasks (paired), own random stream
            rng = np.random.default_rng([seed, ENV_ID[env], WORKER_ID[worker], b, 2000 + int(round(s * 100))])
            reb[s] = {f: mr.rebalance(r, tidx, s, props, rng)[0] for f, r in bt.items()}
        fs = sorted(bt)
        acc = {}   # (c, d, budget, policy) -> lists of (t, p, raw)
        for k in fs:
            def train(s):
                return df.iloc[np.concatenate([reb[s][f] for f in fs if f != k])]
            evals = {d: df.iloc[reb[d][k]] for d in DEP}
            oracle = {}
            for d in DEP:
                trd = train(d)
                oracle[d] = {bud: lp_fit(trd, bud, 1.0) for bud in BUDGETS}
            for c in CAL:
                tr = train(c)
                std = mr.fit_standard(tr); s_tr = std(tr)
                fits = {bud: {"robust LP": lp_fit(tr, bud, 1.0), "nominal LP": lp_fit(tr, bud, 0.0),
                              "eps": mr.tuned_eps(tr.tidx.values, top_alloc(s_tr, bud), bud)} for bud in BUDGETS}
                for d in DEP:
                    te = evals[d]; t_te = te.tidx.values; s_te = std(te)
                    for bud in BUDGETS:
                        f = fits[bud]
                        cand = {"uniform": (np.full(len(te), bud), np.nan),
                                "standard": (top_alloc(s_te, bud), np.nan),
                                "tuned mixture": (f["eps"] * bud + (1 - f["eps"]) * top_alloc(s_te, bud), np.nan)}
                        for pol, (st, pi) in [("robust LP", f["robust LP"]), ("nominal LP", f["nominal LP"]),
                                              ("oracle LP", oracle[d][bud])]:
                            raw = pi[st(te)]
                            cand[pol] = (scale_alloc(raw, bud), raw.mean())
                        for pol, (p, raw) in cand.items():
                            e = acc.setdefault((c, d, bud, pol), ([], [], []))
                            e[0].append(t_te); e[1].append(p); e[2].append((raw, len(te)))
        for (c, d, bud, pol), (ts, ps, raws) in acc.items():
            t = np.concatenate(ts); p = np.concatenate(ps)
            D = mr.recalls(t, p)
            raw = (sum(r * n for r, n in raws) / sum(n for _, n in raws)) if not np.isnan(raws[0][0]) else np.nan
            out.append(dict(env=env, worker=worker, draw=b, cal=c, dep=d, budget=bud, policy=pol,
                            worst=np.nanmin(D), overall=p[t >= 0].mean(), raw_rate=raw,
                            **{f"recall_{TYPES[i]}": D[i] for i in range(T)}))
        pd.DataFrame(out[n0:]).to_csv(ckpt + ".tmp", index=False)
        os.replace(ckpt + ".tmp", ckpt)
        if b in (0, 4) or (b + 1) % 10 == 0:
            print(f"{env} {worker}: draw {b + 1}/{draws} after {time.time() - t0:.0f} s", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("tables", nargs="+", help="env=path")
    ap.add_argument("--draws", type=int, default=50)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--seed", type=int, default=20261216)
    ap.add_argument("--workers", nargs="+", default=["qwen", "llama"], help="worker names in the tables (WP4: qwen14b, haiku)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    tasks = [(env, path, w, args.draws, args.seed, args.out) for env, path in (s.split("=", 1) for s in args.tables)
             for w in args.workers]
    with Pool(args.jobs) as pool:
        res = pool.map(job, tasks, chunksize=1)
    pd.DataFrame([r for rows in res for r in rows]).to_csv(f"{args.out}/wp3_draws.csv", index=False)
    print("done:", args.out)


if __name__ == "__main__":
    main()
