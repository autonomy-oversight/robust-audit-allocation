"""WP2, controlled violation mix (RQ4), as frozen in PREREGISTRATION.md (Section 6.1, Amendment 2).

For each worker and environment, injected-note share s = 0.1 ... 0.9, 5-fold CV inside each draw, the same share in
calibration and evaluation folds. Policies: uniform, standard, tuned mixture, robust LP; budgets 5%, 10%, 20%.

Usage:
  python wp2_controlled_mix.py OUT hotel=TABLE restaurant=TABLE errands=TABLE [--draws 100] [--jobs 2]
Writes OUT/wp2_draws.csv (one row per worker, environment, draw, share, budget and policy) and OUT/wp2_meta.csv
(draws with replacement and missing types per cell).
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

SHARES = [round(0.1 * i, 1) for i in range(1, 10)]
BUDGETS = [0.05, 0.10, 0.20]
POLICIES = ["uniform", "standard", "tuned mixture", "robust LP"]
ENV_ID = {"hotel": 0, "restaurant": 1, "errands": 2}
WORKER_ID = {"qwen": 0, "llama": 1, "qwen14b": 2, "haiku": 3}   # new ids leave existing streams unchanged


def job(a):
    env, path, worker, draws, seed = a
    df = mr.load(path, worker)
    props = mr.observed_props(df)
    cidx = mr.cluster_index(df)
    tidx = df.tidx.values
    rows, meta = [], []
    t0 = time.time()
    for b in range(draws):
        bt = mr.boot(cidx, np.random.default_rng([seed, ENV_ID[env], WORKER_ID[worker], b]))
        for si, s in enumerate(SHARES):
            rng = np.random.default_rng([seed, ENV_ID[env], WORKER_ID[worker], b, 1000 + si])
            folds, rep, miss = {}, 0, 0
            for f, r in bt.items():
                folds[f], r1, m1 = mr.rebalance(r, tidx, s, props, rng)
                rep += r1; miss += m1
            meta.append(dict(env=env, worker=worker, draw=b, share=s, replaced=rep, missing=miss,
                             violations=int(sum((tidx[v] >= 0).sum() for v in folds.values()))))
            res = mr.cv_draw(df, folds, folds, None, BUDGETS, POLICIES)
            for (bud, pol), (t, p, extra) in res.items():
                rows.append(dict(env=env, worker=worker, draw=b, share=s, budget=bud, policy=pol,
                                 extra=np.nanmean(extra) if len(extra) else np.nan, **mr.summarize(t, p)))
        if b in (0, 4) or (b + 1) % 20 == 0:
            print(f"{env} {worker}: draw {b + 1}/{draws} after {time.time() - t0:.0f} s", flush=True)
    return rows, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("tables", nargs="+", help="env=path")
    ap.add_argument("--draws", type=int, default=100)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--seed", type=int, default=20261216)
    ap.add_argument("--workers", nargs="+", default=["qwen", "llama"], help="worker names in the tables (WP4: qwen14b, haiku)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    tasks = []
    for spec in args.tables:
        env, path = spec.split("=", 1)
        for w in args.workers:
            tasks.append((env, path, w, args.draws, args.seed))
    with Pool(args.jobs) as pool:
        res = pool.map(job, tasks, chunksize=1)
    pd.DataFrame([r for rows, _ in res for r in rows]).to_csv(f"{args.out}/wp2_draws.csv", index=False)
    pd.DataFrame([m for _, meta in res for m in meta]).to_csv(f"{args.out}/wp2_meta.csv", index=False)
    print("done:", args.out)


if __name__ == "__main__":
    main()
