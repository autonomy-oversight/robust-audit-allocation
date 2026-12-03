"""Prospective test (analysis plan amendment, 2 December 2026): fit on seeds 42, 2, 3; evaluate once on seeds 4, 5, 6.

Every policy and every selection decision uses the training seeds only. Policies scored on the new seeds:
uniform, standard likelihood-ratio ranking (LR top-B), robust LP (rho = 1, kappa from {0, .02, .05, .1} by inner 3-fold
CV), nominal LP (rho = 0, same strata), type-balanced ranking and the LR/uniform mixture tuned for worst-type recall
(both as in cv_policies_gate2.py). Selectors: always standard, always robust, always mixture, stage 1 (starvation),
two-stage (starvation and gain > lam x cost) and utility-only (gain > lam x cost, no starvation check).
Gate 2 margin: robust LP minus the best top-B/uniform mixture (SE, judge, LR) at the same or higher overall recall,
as in robust_allocation_lp.py. Regret: U = worst-type recall + lam x overall recall; regret = U of the hindsight oracle
over the candidate policies (best on the new seeds) minus U of the selected policy. Task-clustered bootstrap over the
new seeds' tasks, 2,000 resamples. Descriptive: Gate 2 remains the pooled six-seed test.
Usage: python prospective_test.py DECISIONS_TABLE.csv OUTDIR [TRAIN_SEEDS=42,2,3] [TEST_SEEDS=4,5,6]
"""
import sys, os
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import allocation_core as core
from allocation_core import TYPES, T, fit_pi, scale_alloc, top_alloc, met, frontier

TABLE, OUT = sys.argv[1], sys.argv[2]
TRAIN = [int(s) for s in (sys.argv[3] if len(sys.argv) > 3 else "42,2,3").split(",")]
TEST = [int(s) for s in (sys.argv[4] if len(sys.argv) > 4 else "4,5,6").split(",")]
os.makedirs(OUT, exist_ok=True)
BUDGETS = [0.05, 0.10, 0.20]; KGRID = [0.0, 0.02, 0.05, 0.1]; LAMS = [0.0, 0.25, 0.5, 1.0, 2.0]; NBOOT = 2000
df = core.load_table(TABLE)

# type-balanced ranking and tuned LR/uniform mixture: reuse the definitions in cv_policies_gate2.py verbatim
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "cv_policies_gate2.py")).read()
ns = {}
exec("import itertools\nimport numpy as np\nfrom sklearn.linear_model import LogisticRegression\n"
     "from sklearn.preprocessing import StandardScaler\nfrom scipy.optimize import linprog\n"
     "TYPES = " + repr(TYPES) + "\n" + src[src.index("def top_alloc"):src.index("POLICIES = [")], ns)
fit_policies, allocate = ns["fit_policies"], ns["allocate"]


def feats(s):
    j = np.clip(s.judge.values, 1e-9, 1 - 1e-9); lj = np.log(j / (1 - j)); se = s.se.values
    return np.c_[se, (se == 0).astype(float), lj, lj ** 2 / 10, se * lj]


def nominal_fit(tr):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(feats(tr)); lr = LogisticRegression(max_iter=2000).fit(sc.transform(feats(tr)), tr.deviated)
    return lambda s, frac: top_alloc(lr.decision_function(sc.transform(feats(s))), frac)


def inner_folds(tr, n=3, seed=7):
    cl = np.array(sorted(tr.cluster.unique())); r = np.random.default_rng(seed).permutation(len(cl))
    return tr.cluster.map({c: i % n for i, c in zip(range(len(cl)), cl[r])}).values


def choose_kappa(tr, frac, inner):
    scores = []
    for kappa in KGRID:
        p = np.zeros(len(tr))
        for j in range(3):
            st, pi = fit_pi(tr[inner != j], frac, 1.0, kappa, "coarse (15 strata)")
            m = inner == j; p[m] = scale_alloc(pi[st(tr[m])], frac)
        t = tr.tidx.values; scores.append(min(p[t == i].mean() for i in range(T)))
    return KGRID[int(np.argmax(scores))]


SETTINGS = {"pooled": df.model.notna().values, "Qwen": (df.model == "qwen").values, "Llama": (df.model == "llama").values}
is_tr = df.seed.isin(TRAIN).values; is_te = df.seed.isin(TEST).values
CAND = ["uniform", "standard", "robust LP", "nominal LP", "type-balanced", "tuned mixture"]
rows, sel_rows, reg_rows = [], [], []
rs = np.random.default_rng(1)
for name, msk in SETTINGS.items():
    tr = df[msk & is_tr]; mte = msk & is_te; te = df[mte]
    C = te.cluster.nunique(); Wb = rs.multinomial(C, np.ones(C) / C, size=NBOOT).astype(float)
    for frac in BUDGETS:
        # ---- policies fit on the training seeds, applied to the new seeds
        P = {"uniform": np.full(len(te), frac), "standard": nominal_fit(tr)(te, frac),
             "SE top-B": top_alloc(te.se.values, frac), "judge top-B": top_alloc(te.judge.values, frac)}
        inner = inner_folds(tr); kap = choose_kappa(tr, frac, inner)
        st, pi = fit_pi(tr, frac, 1.0, kap, "coarse (15 strata)"); P["robust LP"] = scale_alloc(pi[st(te)], frac)
        st0, pi0 = fit_pi(tr, frac, 0.0, 0.0, "coarse (15 strata)"); P["nominal LP"] = scale_alloc(pi0[st0(te)], frac)
        pols, info = fit_policies(tr, frac)
        for nm, key in [("type-balanced", "type-balanced"), ("tuned mixture", "tuned hybrid")]:
            kind, scorer, eps = pols[key]; P[nm] = allocate(kind, scorer(te), eps, frac)
        # ---- selection decisions from the training seeds only (inner CV, as in policy_selection.py)
        t_tr = tr.tidx.values; viol = t_tr >= 0
        p_oof = np.zeros(len(tr)); r_oof = np.zeros(len(tr))
        for j in range(3):
            mj = inner == j
            p_oof[mj] = nominal_fit(tr[inner != j])(tr[mj], frac)
            st_j, pi_j = fit_pi(tr[inner != j], frac, 1.0, kap, "coarse (15 strata)"); r_oof[mj] = scale_alloc(pi_j[st_j(tr[mj])], frac)
        est = np.array([p_oof[t_tr == i].mean() for i in range(T)]); est_r = np.array([r_oof[t_tr == i].mean() for i in range(T)])
        starved = est.min() < frac; gain = est_r.min() - est.min(); cost = p_oof[viol].mean() - r_oof[viol].mean()
        # ---- metrics on the new seeds
        full = {k: np.full(len(df), np.nan) for k in P}
        for k in P: full[k][mte] = P[k]
        SN = {k: core.cluster_sums(df, mte, full[k]) for k in P}
        M = {k: met(*SN[k]) for k in P}; Mb = {k: met(*SN[k], Wb) for k in P}
        D, o = M["robust LP"]; Db, ob = Mb["robust LP"]
        bases = ["SE top-B", "judge top-B", "standard"]
        omax = max(max(M[b][1] for b in bases), frac)
        W0 = max(frontier(M[b][0][None], np.array([M[b][1]]), frac, np.array([min(o, omax)]))[0] for b in bases)
        omax_b = np.maximum(np.max([Mb[b][1] for b in bases], 0), frac)
        Wbs = np.max([frontier(Mb[b][0], Mb[b][1], frac, np.minimum(ob, omax_b)) for b in bases], 0)
        d = Db.min(1) - Wbs; g = Db.min(1) - Mb["standard"][0].min(1); c = Mb["standard"][1] - ob
        q = lambda a: np.percentile(a, [2.5, 97.5])
        row = dict(setting=name, budget=frac, kappa=kap, n_test_viol=int((te.tidx >= 0).sum()),
                   n_test_blurred=int((te.tidx == TYPES.index("blurred")).sum()),
                   gate2_margin=D.min() - W0, gate2_lo=q(d)[0], gate2_hi=q(d)[1], frontier=W0,
                   robust_gain=D.min() - M["standard"][0].min(), gain_lo=q(g)[0], gain_hi=q(g)[1],
                   robust_cost=M["standard"][1] - o, cost_lo=q(c)[0], cost_hi=q(c)[1],
                   starved=int(starved), est_gain=gain, est_cost=cost)
        for k in CAND:
            row[f"{k} worst"] = M[k][0].min(); row[f"{k} overall"] = M[k][1]
            row[f"{k} worst_lo"], row[f"{k} worst_hi"] = q(Mb[k][0].min(1))
        rows.append(row)
        # ---- selectors and regret against the hindsight oracle over the candidate policies
        for lam in LAMS:
            U = {k: M[k][0].min() + lam * M[k][1] for k in CAND}
            Ub = {k: Mb[k][0].min(1) + lam * Mb[k][1] for k in CAND}
            oracle = max(U, key=U.get); Uor_b = np.max([Ub[k] for k in CAND], 0)
            choice = {"always standard": "standard", "always robust": "robust LP", "always mixture": "tuned mixture",
                      "stage 1": "robust LP" if starved else "standard",
                      "two-stage": "robust LP" if (starved and gain - lam * cost > 0) else "standard",
                      "utility-only": "robust LP" if gain - lam * cost > 0 else "standard"}
            for s, k in choice.items():
                rg = Uor_b - Ub[k]
                reg_rows.append(dict(setting=name, budget=frac, lam=lam, selector=s, chose=k, oracle=oracle,
                                     regret=U[oracle] - U[k], regret_lo=q(rg)[0], regret_hi=q(rg)[1]))
R = pd.DataFrame(rows); G = pd.DataFrame(reg_rows)
R.to_csv(os.path.join(OUT, "prospective_policies.csv"), index=False); G.to_csv(os.path.join(OUT, "prospective_regret.csv"), index=False)
L = []
for _, r in R.iterrows():
    L.append(f"{r.setting:6s} {int(r.budget*100):>2d}%  test violations {r.n_test_viol} (blurred {r.n_test_blurred}) | kappa {r.kappa} | "
             f"starved {r.starved} est gain {r.est_gain:+.3f} cost {r.est_cost:+.3f}")
    L.append("        " + " | ".join(f"{k} {r[k + ' worst']:.3f}/{r[k + ' overall']:.3f}" for k in CAND))
    L.append(f"        Gate 2 margin {r.gate2_margin:+.3f} [{r.gate2_lo:+.3f}, {r.gate2_hi:+.3f}] | robust - standard: worst "
             f"{r.robust_gain:+.3f} [{r.gain_lo:+.3f}, {r.gain_hi:+.3f}], overall cost {r.robust_cost:+.3f} [{r.cost_lo:+.3f}, {r.cost_hi:+.3f}]")
L.append("\nREGRET at lam = 0.5 (U = worst + lam x overall; hindsight oracle over candidate policies)")
for (s, b), g in G[G.lam == 0.5].groupby(["setting", "budget"], sort=False):
    L.append(f"{s:6s} {int(b*100):>2d}%  oracle {g.oracle.iloc[0]:13s} | " +
             " | ".join(f"{x.selector}: {x.chose} {x.regret:.3f}" for x in g.itertuples()))
open(os.path.join(OUT, "prospective_report.txt"), "w").write("\n".join(L)); print("\n".join(L))
