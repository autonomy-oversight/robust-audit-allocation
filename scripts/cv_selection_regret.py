"""Selector comparison and regret under task-level cross-validation (analysis-plan amendments of 2 December 2026).

For each outer fold, every candidate policy (uniform, standard LR top-B, robust LP with kappa by inner CV, nominal LP,
type-balanced ranking, tuned LR/uniform mixture) is fit on the training folds and applied to the held-out fold.
Selectors decide from the training folds only: always standard, always robust, always mixture, stage 1 (starvation),
two-stage (starvation and gain > lam x cost) and utility-only (gain > lam x cost). Held-out metrics are pooled over
folds. Utility U = worst-type recall + lam x overall recall; regret = U of the hindsight oracle over the candidate
policies (best on the pooled held-out data) minus U of the selector. Task-clustered bootstrap, 2,000 resamples.
Usage: python cv_selection_regret.py DECISIONS_TABLE.csv OUTDIR ENV_NAME
"""
import sys, os
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import allocation_core as core
from allocation_core import scale_alloc, top_alloc, met
from selection_common import (CAND, fit_policies, allocate, nominal_fit, fit_pi, inner_folds, choose_kappa,
                              inner_oof, estimates, decide)

TABLE, OUT, ENV = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(OUT, exist_ok=True)
BUDGETS = [0.05, 0.10, 0.20]; LAMS = [0.0, 0.25, 0.5, 1.0, 2.0]; NBOOT = 2000; NFOLD = 5
df = core.load_table(TABLE, NFOLD)
SETTINGS = {"pooled": df.model.notna().values, "Qwen": (df.model == "qwen").values, "Llama": (df.model == "llama").values}
SEL = ["always standard", "always robust", "always mixture", "stage 1", "two-stage", "utility-only"]
rs = np.random.default_rng(1)
pol_rows, reg_rows = [], []
for name, msk in SETTINGS.items():
    C = df[msk].cluster.nunique(); Wb = rs.multinomial(C, np.ones(C) / C, size=NBOOT).astype(float)
    for frac in BUDGETS:
        P = {k: np.full(len(df), np.nan) for k in CAND}
        S = {(s, l): np.full(len(df), np.nan) for s in SEL for l in LAMS}
        nsw = {(s, l): 0 for s in ["stage 1", "two-stage", "utility-only"] for l in LAMS}
        for k in range(NFOLD):
            tr = df[msk & (df.fold != k).values]; m = msk & (df.fold == k).values; te = df[m]
            inner = inner_folds(tr); kap = choose_kappa(tr, frac, inner)
            P["uniform"][m] = frac
            P["standard"][m] = nominal_fit(tr)(te, frac)
            st, pi = fit_pi(tr, frac, 1.0, kap); P["robust LP"][m] = scale_alloc(pi[st(te)], frac)
            st0, pi0 = fit_pi(tr, frac, 0.0, 0.0); P["nominal LP"][m] = scale_alloc(pi0[st0(te)], frac)
            pols, _ = fit_policies(tr, frac)
            for nm, key in [("type-balanced", "type-balanced"), ("tuned mixture", "tuned hybrid")]:
                kind, scorer, eps = pols[key]; P[nm][m] = allocate(kind, scorer(te), eps, frac)
            est, gain, cost = estimates(*inner_oof(tr, frac, kap, inner), tr.tidx.values)
            for l in LAMS:
                d = decide(est, gain, cost, frac, l)
                S[("always standard", l)][m] = P["standard"][m]; S[("always robust", l)][m] = P["robust LP"][m]
                S[("always mixture", l)][m] = P["tuned mixture"][m]
                for s in ["stage 1", "two-stage", "utility-only"]:
                    S[(s, l)][m] = P["robust LP"][m] if d[s] else P["standard"][m]; nsw[(s, l)] += int(d[s])
        M = {k: met(*core.cluster_sums(df, msk, P[k])) for k in CAND}
        Mb = {k: met(*core.cluster_sums(df, msk, P[k]), Wb) for k in CAND}
        for k in CAND:
            lo, hi = np.percentile(Mb[k][0].min(1), [2.5, 97.5])
            pol_rows.append(dict(env=ENV, setting=name, budget=frac, policy=k, worst=M[k][0].min(), worst_lo=lo,
                                 worst_hi=hi, overall=M[k][1]))
        for l in LAMS:
            U = {k: M[k][0].min() + l * M[k][1] for k in CAND}; oracle = max(U, key=U.get)
            Uor_b = np.max([Mb[k][0].min(1) + l * Mb[k][1] for k in CAND], 0)
            for s in SEL:
                Ms = met(*core.cluster_sums(df, msk, S[(s, l)])); Msb = met(*core.cluster_sums(df, msk, S[(s, l)]), Wb)
                us = Ms[0].min() + l * Ms[1]; rg = Uor_b - (Msb[0].min(1) + l * Msb[1])
                reg_rows.append(dict(env=ENV, setting=name, budget=frac, lam=l, selector=s, worst=Ms[0].min(),
                                     overall=Ms[1], oracle=oracle, regret=U[oracle] - us,
                                     regret_lo=np.percentile(rg, 2.5), regret_hi=np.percentile(rg, 97.5),
                                     folds_switched=nsw.get((s, l), {"always robust": 5, "always mixture": np.nan}.get(s, 0))))
        print(f"{ENV} {name} {int(frac*100)}% done", flush=True)
pd.DataFrame(pol_rows).to_csv(os.path.join(OUT, "cv_policies_all.csv"), index=False)
R = pd.DataFrame(reg_rows); R.to_csv(os.path.join(OUT, "cv_selection_regret.csv"), index=False)
L = [f"MEAN REGRET over settings x budgets ({ENV}); rows = lam"]
L.append(R.groupby(["lam", "selector"]).regret.mean().unstack()[SEL].round(3).to_string())
L.append("\nAT lam = 0.5")
for (s, b), g in R[R.lam == 0.5].groupby(["setting", "budget"], sort=False):
    L.append(f"{s:6s} {int(b*100):>2d}%  oracle {g.oracle.iloc[0]:13s} | " +
             " | ".join(f"{x.selector} {x.regret:.3f} [{x.regret_lo:.3f}, {x.regret_hi:.3f}]" for x in g.itertuples()))
open(os.path.join(OUT, "cv_selection_report.txt"), "w").write("\n".join(L)); print("\n".join(L))
