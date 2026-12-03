"""Limited-label selection (analysis-plan amendments of 2 December 2026), two settings, under task-level CV.

In each outer fold, n training actions are audited uniformly at random (without replacement), n in {250, 500, 1000,
2000}, REPS draws per fold.
Setting 1, selection only: the standard and robust policies are trained on all training labels; both selection stages
are estimated from the n audited actions only (their inner-CV out-of-fold audit probabilities).
Setting 2, end to end: the standard policy, the robust LP (kappa by inner CV) and both stages are fit on the n audited
actions only. Robust LP constraints cover the violation types present in the sample.
Reported per setting: held-out worst-type and overall recall of always standard, always robust, stage 1 and two-stage
(lam = 0.5), averaged over draws, and the share of draws in which each rule makes the full-label decision.
Usage: python limited_label_selection.py DECISIONS_TABLE.csv OUTDIR ENV_NAME [REPS=10]
"""
import sys, os
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import allocation_core as core
from allocation_core import scale_alloc, met
from selection_common import nominal_fit, fit_pi, inner_folds, choose_kappa, inner_oof, estimates, decide

TABLE, OUT, ENV = sys.argv[1], sys.argv[2], sys.argv[3]
REPS = int(sys.argv[4]) if len(sys.argv) > 4 else 10
os.makedirs(OUT, exist_ok=True)
BUDGETS = [0.05, 0.10, 0.20]; NS = [250, 500, 1000, 2000]; LAM = 0.5; NFOLD = 5
df = core.load_table(TABLE, NFOLD)
SETTINGS = {"pooled": df.model.notna().values, "Qwen": (df.model == "qwen").values, "Llama": (df.model == "llama").values}
RULES = ["always standard", "always robust", "stage 1", "two-stage"]
rng = np.random.default_rng(11)
rows = []
for name, msk in SETTINGS.items():
    for frac in BUDGETS:
        # arrays: [setting][n][rep][rule] -> full-length allocation
        A = {(s, n, r, q): np.full(len(df), np.nan) for s in (1, 2) for n in NS for r in range(REPS) for q in RULES}
        agree = {(s, n, q): [] for s in (1, 2) for n in NS for q in ("stage 1", "two-stage")}
        for k in range(NFOLD):
            tr = df[msk & (df.fold != k).values].reset_index(drop=True); m = msk & (df.fold == k).values; te = df[m]
            inner = inner_folds(tr); kap = choose_kappa(tr, frac, inner)
            p_oof, r_oof = inner_oof(tr, frac, kap, inner); t_tr = tr.tidx.values
            full = decide(*estimates(p_oof, r_oof, t_tr), frac, LAM)
            P_std = nominal_fit(tr)(te, frac); st, pi = fit_pi(tr, frac, 1.0, kap); P_rob = scale_alloc(pi[st(te)], frac)
            for n in NS:
                if n > len(tr):
                    continue
                for r in range(REPS):
                    idx = rng.choice(len(tr), n, replace=False)
                    # setting 1: full-label policies, stages from the n audits
                    d1 = decide(*estimates(p_oof[idx], r_oof[idx], t_tr[idx]), frac, LAM)
                    A[(1, n, r, "always standard")][m] = P_std; A[(1, n, r, "always robust")][m] = P_rob
                    for q in ("stage 1", "two-stage"):
                        A[(1, n, r, q)][m] = P_rob if d1[q] else P_std; agree[(1, n, q)].append(d1[q] == full[q])
                    # setting 2: everything from the n audits
                    sub = tr.iloc[idx].reset_index(drop=True)
                    if sub.deviated.nunique() < 2:
                        ps = pr = np.full(m.sum(), frac); d2 = {"stage 1": False, "two-stage": False}
                    else:
                        inn = inner_folds(sub); k2 = choose_kappa(sub, frac, inn)
                        d2 = decide(*estimates(*inner_oof(sub, frac, k2, inn), sub.tidx.values), frac, LAM)
                        ps = nominal_fit(sub)(te, frac); st2, pi2 = fit_pi(sub, frac, 1.0, k2); pr = scale_alloc(pi2[st2(te)], frac)
                    A[(2, n, r, "always standard")][m] = ps; A[(2, n, r, "always robust")][m] = pr
                    for q in ("stage 1", "two-stage"):
                        A[(2, n, r, q)][m] = pr if d2[q] else ps; agree[(2, n, q)].append(d2[q] == full[q])
        for s in (1, 2):
            for n in NS:
                for q in RULES:
                    W, O = [], []
                    for r in range(REPS):
                        a = A[(s, n, r, q)]
                        if np.isnan(a[msk]).any():
                            continue
                        D, o = met(*core.cluster_sums(df, msk, a)); W.append(D.min()); O.append(o)
                    if not W:
                        continue
                    rows.append(dict(env=ENV, setting=name, budget=frac, label_setting="selection only" if s == 1 else "end to end",
                                     n_audits=n, rule=q, worst=np.mean(W), worst_sd=np.std(W), overall=np.mean(O),
                                     agree_full_label=np.mean(agree[(s, n, q)]) if q in ("stage 1", "two-stage") else np.nan))
        print(f"{ENV} {name} {int(frac*100)}% done", flush=True)
R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT, "limited_label_selection.csv"), index=False)
L = []
for (lab, name, frac), g in R.groupby(["label_setting", "setting", "budget"], sort=False):
    L.append(f"{ENV} | {lab:14s} | {name:6s} {int(frac*100):>2d}%")
    for n, h in g.groupby("n_audits"):
        L.append(f"    n={n:<5d} " + " | ".join(
            f"{x.rule} {x.worst:.3f}/{x.overall:.3f}" + (f" agree {x.agree_full_label:.2f}" if not np.isnan(x.agree_full_label) else "")
            for x in h.itertuples()))
open(os.path.join(OUT, "limited_label_report.txt"), "w").write("\n".join(L)); print("\n".join(L))
