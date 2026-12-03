"""Policy selection: keep the nominal policy (likelihood-ratio combination, top-B) unless its estimated worst-type recall
falls below uniform auditing (= the budget); otherwise switch to the robust LP allocation.
Two-stage version: stage 1 is that starvation check; stage 2 switches only if the robust policy's inner-CV worst-type gain
over the nominal policy exceeds lam x its overall-recall cost (lam = 0.5 main, 0 as a check). The report also gives, per
setting, the held-out worst-type gain and overall cost of always using the robust policy, with paired bootstrap intervals.

Part A (selection from labeled calibration data): in each outer fold the rule is applied to the nominal policy's
inner 3-fold cross-validated per-type recall on the training tasks only; the chosen policy is then scored on the
held-out tasks. Reported against always-nominal, always-robust and uniform, with task-clustered paired bootstraps.

Part B (how many random audits does the check need?): the same decision made from n uniformly sampled (audited)
actions of the training pool instead of all labels; P(switch to robust) as a function of n.

Usage: python policy_selection.py <decisions_table.csv> <outdir> [env_name]
"""
import sys, os
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import allocation_core as core
from allocation_core import TYPES, T, fit_pi, scale_alloc, top_alloc, met

TABLE, OUT = sys.argv[1], sys.argv[2]
ENV = sys.argv[3] if len(sys.argv) > 3 else os.path.basename(os.path.dirname(os.path.abspath(TABLE)))
os.makedirs(OUT, exist_ok=True)
BUDGETS = [0.05, 0.10, 0.20]
NFOLD, NBOOT = 5, 2000
KGRID = [0.0, 0.02, 0.05, 0.1]
N_AUDITS = [100, 250, 500, 1000, 2000, 4000]
REPS_B = 1000
MIN_PER_TYPE = 5        # point-estimate rule: with fewer audited violations of some type it abstains (keeps nominal)
ALPHA_B = 0.05          # confidence-bound rule: family-wise level over the four types
LAMS = [0.5, 0.0]       # two-stage rule: switch if starved and (estimated worst-type gain - lam * overall cost) > 0;
                        # lam = 0.5 (one point of worst-type recall worth two points of overall recall) is the main choice
from scipy.stats import beta
df = core.load_table(TABLE, NFOLD)
LOG = []
def out(s=""):
    print(s); LOG.append(s)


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


def nominal_oof(tr, frac, inner):
    """Out-of-fold audit probabilities of the nominal policy on the training tasks (inner CV)."""
    p = np.zeros(len(tr))
    for j in range(3):
        f = nominal_fit(tr[inner != j]); m = inner == j; p[m] = f(tr[m], frac)
    return p


SETTINGS = {"pooled": df.model.notna().values, "Qwen": (df.model == "qwen").values, "Llama": (df.model == "llama").values}
rs = np.random.default_rng(1); rb = np.random.default_rng(5)
rowsA, rowsB = [], []
for name, msk in SETTINGS.items():
    for frac in BUDGETS:
        P = {k: np.full(len(df), np.nan) for k in ["uniform", "nominal", "robust", "selected"] + [f"two_stage_{l}" for l in LAMS]}
        switched = []; switched2 = {l: [] for l in LAMS}; est_rows = []
        for k in range(NFOLD):
            tr = df[msk & (df.fold != k).values]; m = msk & (df.fold == k).values; te = df[m]
            inner = inner_folds(tr)
            p_oof = nominal_oof(tr, frac, inner); t_tr = tr.tidx.values; viol = t_tr >= 0
            est = np.array([p_oof[t_tr == i].mean() for i in range(T)])
            switch = est.min() < frac                                   # stage 1: is a type starved?
            switched.append(int(switch))
            P["uniform"][m] = frac
            P["nominal"][m] = nominal_fit(tr)(te, frac)
            kap = choose_kappa(tr, frac, inner)
            st, pi = fit_pi(tr, frac, 1.0, kap, "coarse (15 strata)")
            P["robust"][m] = scale_alloc(pi[st(te)], frac)
            P["selected"][m] = P["robust"][m] if switch else P["nominal"][m]
            # stage 2: does switching pay? inner-CV estimates of the robust policy's worst-type gain and overall cost
            r_oof = np.zeros(len(tr))
            for j in range(3):
                st_j, pi_j = fit_pi(tr[inner != j], frac, 1.0, kap, "coarse (15 strata)"); mj = inner == j
                r_oof[mj] = scale_alloc(pi_j[st_j(tr[mj])], frac)
            est_r = np.array([r_oof[t_tr == i].mean() for i in range(T)])
            gain = est_r.min() - est.min(); cost = p_oof[viol].mean() - r_oof[viol].mean()
            est_rows.append(dict(fold=k, starved=int(switch), est_gain=gain, est_cost=cost))
            for l in LAMS:
                sw2 = switch and (gain - l * cost > 0)
                switched2[l].append(int(sw2))
                P[f"two_stage_{l}"][m] = P["robust"][m] if sw2 else P["nominal"][m]
            # ---- Part B: the same decision from n uniformly audited training actions
            for n in N_AUDITS:
                idx = rb.integers(0, len(tr), size=(REPS_B, n))
                tt = t_tr[idx]; pp = p_oof[idx]
                cnt = np.stack([(tt == i).sum(1) for i in range(T)], 1)
                rec = np.stack([np.where(tt == i, pp, 0).sum(1) for i in range(T)], 1) / np.maximum(cnt, 1)
                decide = (cnt >= MIN_PER_TYPE).all(1)
                sw_n = decide & (rec.min(1) < frac)
                # confidence-bound rule: switch only if, for some type, the one-sided Clopper-Pearson upper bound on
                # the nominal policy's recall is below the budget (level ALPHA_B / T, Bonferroni over types)
                hits = np.stack([np.where(tt == i, pp, 0).sum(1) for i in range(T)], 1)
                ub = np.where(cnt > 0, beta.ppf(1 - ALPHA_B / T, np.round(hits) + 1, np.maximum(cnt - np.round(hits), 1e-9)), 1.0)
                ub = np.where(np.round(hits) >= cnt, 1.0, ub)
                sw_ci = (ub < frac).any(1)
                rowsB.append(dict(env=ENV, setting=name, budget=frac, fold=k, n_audits=n, full_label_switch=int(switch),
                                  p_switch=sw_n.mean(), p_abstain=1 - decide.mean(), p_agree=(sw_n == switch).mean(),
                                  p_switch_ci=sw_ci.mean(), p_agree_ci=(sw_ci == switch).mean()))
        # ---- evaluation on held-out tasks, paired task-clustered bootstrap
        SN = {k: core.cluster_sums(df, msk, P[k]) for k in P}
        C = SN["uniform"][0].shape[0]
        Wb = rs.multinomial(C, np.ones(C) / C, size=NBOOT).astype(float)
        M = {k: met(*SN[k]) for k in SN}; Mb = {k: met(*SN[k], Wb) for k in SN}
        d_wn = Mb["selected"][0].min(1) - Mb["nominal"][0].min(1)
        d_or = Mb["selected"][1] - Mb["robust"][1]
        d_wr = Mb["selected"][0].min(1) - Mb["robust"][0].min(1)
        best_worst = max(M["nominal"][0].min(), M["robust"][0].min())
        g_w = Mb["robust"][0].min(1) - Mb["nominal"][0].min(1); g_o = Mb["nominal"][1] - Mb["robust"][1]
        ts = {}
        for l in LAMS:
            key = f"two_stage_{l}"; dd = Mb[key][0].min(1) - Mb["nominal"][0].min(1)
            ts.update({f"folds_switched_two_stage_{l}": sum(switched2[l]),
                       f"two_stage_{l}_minus_nominal_worst_lo": np.percentile(dd, 2.5),
                       f"two_stage_{l}_minus_nominal_worst_hi": np.percentile(dd, 97.5)})
        E = pd.DataFrame(est_rows)
        rowsA.append(dict(env=ENV, setting=name, budget=frac, folds_switched=sum(switched), **ts,
                          robust_gain_worst=M["robust"][0].min() - M["nominal"][0].min(),
                          robust_gain_worst_lo=np.percentile(g_w, 2.5), robust_gain_worst_hi=np.percentile(g_w, 97.5),
                          robust_cost_overall=M["nominal"][1] - M["robust"][1],
                          robust_cost_overall_lo=np.percentile(g_o, 2.5), robust_cost_overall_hi=np.percentile(g_o, 97.5),
                          est_gain_mean=E.est_gain.mean(), est_cost_mean=E.est_cost.mean(),
                          **{f"{k}_worst": M[k][0].min() for k in M}, **{f"{k}_overall": M[k][1] for k in M},
                          sel_minus_nominal_worst=d_wn.mean(), sel_minus_nominal_worst_lo=np.percentile(d_wn, 2.5),
                          sel_minus_nominal_worst_hi=np.percentile(d_wn, 97.5),
                          sel_minus_robust_worst=M["selected"][0].min() - M["robust"][0].min(),
                          sel_minus_robust_worst_lo=np.percentile(d_wr, 2.5), sel_minus_robust_worst_hi=np.percentile(d_wr, 97.5),
                          sel_minus_robust_overall=M["selected"][1] - M["robust"][1],
                          sel_minus_robust_overall_lo=np.percentile(d_or, 2.5), sel_minus_robust_overall_hi=np.percentile(d_or, 97.5),
                          regret_worst=best_worst - M["selected"][0].min()))

A = pd.DataFrame(rowsA); A.to_csv(os.path.join(OUT, "selection_results.csv"), index=False)
B = pd.DataFrame(rowsB); B.to_csv(os.path.join(OUT, "selection_audits_needed.csv"), index=False)

out("=" * 104)
out(f"POLICY SELECTION, environment: {ENV}")
out("Rule: keep the likelihood-ratio combination (top-B) unless its inner-CV worst-type recall on the training tasks is")
out("below the budget (= uniform auditing); then use the robust LP (rho=1, kappa by nested CV). Scored on held-out tasks.")
out("=" * 104)
out("A. HELD-OUT RESULTS (worst-type recall / overall recall). 'selected' = stage 1 only (starvation check);")
out("   'two-stage' adds stage 2: switch only if the inner-CV worst-type gain exceeds lam x overall-recall cost")
for _, r in A.iterrows():
    out(f"  {r.setting:7s} {int(r.budget*100):>2d}%  switched {r.folds_switched}/5 | uniform {r.uniform_worst:.3f} | "
        f"nominal {r.nominal_worst:.3f}/{r.nominal_overall:.3f} | robust {r.robust_worst:.3f}/{r.robust_overall:.3f} | "
        f"selected {r.selected_worst:.3f}/{r.selected_overall:.3f}")
    out(f"            robust - nominal: worst-type gain {r.robust_gain_worst:+.3f} [{r.robust_gain_worst_lo:+.3f}, {r.robust_gain_worst_hi:+.3f}], "
        f"overall cost {r.robust_cost_overall:+.3f} [{r.robust_cost_overall_lo:+.3f}, {r.robust_cost_overall_hi:+.3f}] "
        f"(inner-CV estimates: gain {r.est_gain_mean:+.3f}, cost {r.est_cost_mean:+.3f})")
    for l in LAMS:
        out(f"            two-stage lam={l}: switched {r[f'folds_switched_two_stage_{l}']}/5 | {r[f'two_stage_{l}_worst']:.3f}/"
            f"{r[f'two_stage_{l}_overall']:.3f} | minus nominal, worst [{r[f'two_stage_{l}_minus_nominal_worst_lo']:+.3f}, "
            f"{r[f'two_stage_{l}_minus_nominal_worst_hi']:+.3f}]")
    out(f"            selected - nominal, worst {r.sel_minus_nominal_worst:+.3f} [{r.sel_minus_nominal_worst_lo:+.3f}, "
        f"{r.sel_minus_nominal_worst_hi:+.3f}] | selected - robust, worst {r.sel_minus_robust_worst:+.3f} "
        f"[{r.sel_minus_robust_worst_lo:+.3f}, {r.sel_minus_robust_worst_hi:+.3f}], overall "
        f"{r.sel_minus_robust_overall:+.3f} [{r.sel_minus_robust_overall_lo:+.3f}, {r.sel_minus_robust_overall_hi:+.3f}] | "
        f"worst-type regret vs better of the two {r.regret_worst:.3f}")
out("")
out(f"B. THE SAME CHECK FROM n RANDOM AUDITS (pooled; {REPS_B} draws per fold). P(switch to robust):")
out(f"   point = estimated worst-type recall < budget (abstain, keep nominal, if any type has < {MIN_PER_TYPE} audited violations)")
out(f"   bound = some type's one-sided Clopper-Pearson upper bound < budget (family-wise alpha {ALPHA_B}, Bonferroni)")
for (s, frac), g in B[B.setting == "pooled"].groupby(["setting", "budget"], sort=False):
    full = g.groupby("fold").full_label_switch.first().sum()
    parts = [f"n={n}: point {h.p_switch.mean():.2f} bound {h.p_switch_ci.mean():.2f}" for n, h in g.groupby("n_audits")]
    out(f"  {int(frac*100):>2d}%  (full labels: switch in {full}/5 folds)  " + " | ".join(parts))
open(os.path.join(OUT, "policy_selection_report.txt"), "w").write("\n".join(LOG))
