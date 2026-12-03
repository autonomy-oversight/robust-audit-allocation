"""Robust audit allocation over monitor-score strata (project weeks 3-4).

Worst-case recall = (1-rho) * sum_t w_hat_t D_t(pi) + rho * min_t D_t(pi) - kappa * (max_k pi_k - min_k pi_k),
solved as a linear program. Outputs: LP structure check, price-of-robustness path, measured shift sizes,
Gate 2 margin as a function of kappa, and the final Gate 2 test with kappa chosen by nested cross-validation.
Usage: python robust_allocation_lp.py <decisions_table.csv> <outdir>
"""
import sys, os, itertools
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import allocation_core as core
from allocation_core import TYPES, T, BINS, Strata, type_dists, solve, scale_alloc, top_alloc, fit_pi, met, frontier

TABLE, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
BUDGETS = [0.05, 0.10, 0.20]
NFOLD, NBOOT = 5, 2000
df = core.load_table(TABLE, NFOLD)
LOG = []
def out(s=""):
    print(s); LOG.append(s)


def cluster_sums(mask, p):
    return core.cluster_sums(df, mask, p)


SETTINGS = {
    "pooled": ((df.model.notna()).values, (df.model.notna()).values),
    "Qwen": ((df.model == "qwen").values, (df.model == "qwen").values),
    "Llama": ((df.model == "llama").values, (df.model == "llama").values),
    "Qwen->Llama": ((df.model == "qwen").values, (df.model == "llama").values),
    "Llama->Qwen": ((df.model == "llama").values, (df.model == "qwen").values),
}


def cv_baselines(trs, tes, frac):
    """Out-of-fold allocations for the top-B baselines (needed for the frontier)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    def feats(s):
        j = np.clip(s.judge.values, 1e-9, 1 - 1e-9); lj = np.log(j / (1 - j)); se = s.se.values
        return np.c_[se, (se == 0).astype(float), lj, lj ** 2 / 10, se * lj]
    P = {b: np.full(len(df), np.nan) for b in ["SE top-B", "judge top-B", "LR combination"]}
    for k in range(NFOLD):
        tr = df[trs & (df.fold != k).values]; m = tes & (df.fold == k).values; te = df[m]
        sc = StandardScaler().fit(feats(tr)); lr = LogisticRegression(max_iter=2000).fit(sc.transform(feats(tr)), tr.deviated)
        P["SE top-B"][m] = top_alloc(te.se.values, frac)
        P["judge top-B"][m] = top_alloc(te.judge.values, frac)
        P["LR combination"][m] = top_alloc(lr.decision_function(sc.transform(feats(te))), frac)
    return P


def cv_robust(trs, tes, frac, rho, kappa, cfg, structure=None):
    p = np.full(len(df), np.nan)
    for k in range(NFOLD):
        tr = df[trs & (df.fold != k).values]; m = tes & (df.fold == k).values
        st, pi = fit_pi(tr, frac, rho, kappa, cfg)
        if structure is not None:
            structure.append(dict(K=st.K, fractional=int(((pi > 1e-6) & (pi < 1 - 1e-6)).sum()),
                                  zero=int((pi <= 1e-6).sum()), one=int((pi >= 1 - 1e-6).sum())))
        p[m] = scale_alloc(pi[st(df[m])], frac)
    return p


# ================================================================== 1. LP structure
out("=" * 92); out("1. STRUCTURE OF THE MAX-MIN SOLUTION (rho=1, kappa=0): fractional strata per training fold (bound: T=4)")
out("=" * 92)
for cfg in BINS:
    for frac in BUDGETS:
        rec = []
        cv_robust(np.ones(len(df), bool), np.ones(len(df), bool), frac, 1.0, 0.0, cfg, rec)
        r = pd.DataFrame(rec)
        out(f"  {cfg:20s} budget {int(frac*100):>2d}%: strata {r.K.iloc[0]}, fractional {r.fractional.tolist()}, "
            f"fully audited {r.one.tolist()}, never audited {r.zero.tolist()}")

# ================================================================== 2. price of robustness path
out(""); out("=" * 92)
out("2. PRICE OF ROBUSTNESS (pooled CV, coarse strata, kappa=0): rho = weight on the worst type")
out("=" * 92)
path = []
for frac in [0.10, 0.20]:
    for rho in [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]:
        p = cv_robust(np.ones(len(df), bool), np.ones(len(df), bool), frac, rho, 0.0, "coarse (15 strata)")
        D, o = met(*cluster_sums(np.ones(len(df), bool), p))
        path.append(dict(budget=frac, rho=rho, overall=o, worst=D.min(), **{t: D[i] for i, t in enumerate(TYPES)}))
        out(f"  {int(frac*100):>2d}%  rho={rho:<4}  overall {o:.3f}  worst-type {D.min():.3f}   per type " +
            " ".join(f"{d:.2f}" for d in D))
pd.DataFrame(path).to_csv(os.path.join(OUT, "robustness_path.csv"), index=False)

# ================================================================== 3. measured shift sizes
out(""); out("=" * 92)
out("3. HOW LARGE ARE SHIFTS IN EACH TYPE'S SCORE DISTRIBUTION? total-variation distance over coarse strata")
out("   (strata fitted on all data; 'seed' = between the three seeds of one model; 'model' = Qwen vs Llama, same seeds)")
out("=" * 92)
st_all = Strata(df, "coarse (15 strata)")
tv = []
for t in range(T):
    seeds = []
    for model in ["qwen", "llama"]:
        Fs = [type_dists(st_all, df[(df.model == model) & (df.seed == s)])[t] for s in [42, 2, 3]]
        seeds += [0.5 * np.abs(a - b).sum() for a, b in itertools.combinations(Fs, 2)]
    fq = type_dists(st_all, df[df.model == "qwen"])[t]; fl = type_dists(st_all, df[df.model == "llama"])[t]
    # null reference for the model distance: TV between two random halves of the pooled data (same sizes)
    rng = np.random.default_rng(t); pool = df[df.tidx == t]; null = []
    for _ in range(200):
        msk = rng.random(len(pool)) < (pool.model == "qwen").mean()
        a = np.bincount(st_all(pool[msk]), minlength=st_all.K) / msk.sum()
        b = np.bincount(st_all(pool[~msk]), minlength=st_all.K) / (~msk).sum()
        null.append(0.5 * np.abs(a - b).sum())
    tv.append(dict(type=TYPES[t], seed_mean=np.mean(seeds), seed_max=np.max(seeds), model=0.5 * np.abs(fq - fl).sum(),
                   null_mean=np.mean(null), null_95=np.percentile(null, 95)))
    r = tv[-1]
    out(f"  {TYPES[t]:12s} seed-to-seed TV mean {r['seed_mean']:.2f} (max {r['seed_max']:.2f}) | Qwen vs Llama TV "
        f"{r['model']:.2f} | sampling-noise reference {r['null_mean']:.2f} (95th pct {r['null_95']:.2f})")
tvd = pd.DataFrame(tv); tvd.to_csv(os.path.join(OUT, "shift_sizes.csv"), index=False)

# ================================================================== 4. transfer vs kappa, and Gate 2 for chosen configs
out(""); out("=" * 92)
out("4. WORST-TYPE RECALL AND GATE 2 MARGIN AS A FUNCTION OF kappa (rho=1, coarse strata)")
out("   margin = worst-type recall minus best top-B/uniform mixture at >= the same overall recall; paired bootstrap")
out("=" * 92)
rs = np.random.default_rng(1)
KAPPAS = [0.0, 0.02, 0.05, 0.1, 0.2, 0.4]
rows = []
for name, (trs, tes) in SETTINGS.items():
    for frac in BUDGETS:
        base = cv_baselines(trs, tes, frac)
        SNb = {b: cluster_sums(tes, p) for b, p in base.items()}
        C = SNb["SE top-B"][0].shape[0]
        Wb = rs.multinomial(C, np.ones(C) / C, size=NBOOT).astype(float)
        bm = {b: met(*SNb[b]) for b in SNb}; bmb = {b: met(*SNb[b], Wb) for b in SNb}
        for kappa in KAPPAS:
            for cfg in (BINS if kappa in (0.0, 0.05) else ["coarse (15 strata)"]):
                p = cv_robust(trs, tes, frac, 1.0, kappa, cfg)
                S, N = cluster_sums(tes, p)
                D, o = met(S, N); Db, ob = met(S, N, Wb)
                omax = max(max(bm[b][1] for b in bm), frac)
                W0 = max(frontier(bm[b][0][None], np.array([bm[b][1]]), frac, np.array([min(o, omax)]))[0] for b in bm)
                omax_b = np.maximum(np.max([bmb[b][1] for b in bmb], 0), frac)
                Wbs = np.max([frontier(bmb[b][0], bmb[b][1], frac, np.minimum(ob, omax_b)) for b in bmb], 0)
                d = Db.min(1) - Wbs
                lo, hi = np.percentile(d, [2.5, 97.5])
                rows.append(dict(setting=name, budget=frac, kappa=kappa, strata=cfg, overall=o, worst=D.min(),
                                 frontier=W0, margin=D.min() - W0, lo=lo, hi=hi, p=(d <= 0).mean(),
                                 **{t: D[i] for i, t in enumerate(TYPES)}))
                r = rows[-1]
                out(f"  {name:12s} {int(frac*100):>2d}%  kappa={kappa:<5} {cfg[:6]:6s} overall {o:.3f} worst {D.min():.3f} "
                    f"| margin {r['margin']:+.3f} [{lo:+.3f}, {hi:+.3f}] p={r['p']:.3f}")
res = pd.DataFrame(rows); res.to_csv(os.path.join(OUT, "kappa_gate2.csv"), index=False)
open(os.path.join(OUT, "robust_allocation_report.txt"), "w").write("\n".join(LOG))

# ================================================================== 5. final policy: kappa chosen by nested CV (no test peeking)
out(""); out("=" * 92)
out("5. FINAL GATE 2 TEST: rho=1, coarse strata, kappa in {0, 0.02, 0.05, 0.1} chosen by inner 3-fold CV on training tasks")
out("=" * 92)
KGRID = [0.0, 0.02, 0.05, 0.1]

def choose_kappa(tr, frac):
    cl = np.array(sorted(tr.cluster.unique())); r = np.random.default_rng(7).permutation(len(cl))
    inner = tr.cluster.map({c: i % 3 for i, c in zip(range(len(cl)), cl[r])}).values
    scores = []
    for kappa in KGRID:
        p = np.zeros(len(tr))
        for j in range(3):
            st, pi = fit_pi(tr[inner != j], frac, 1.0, kappa, "coarse (15 strata)")
            m = inner == j
            p[m] = scale_alloc(pi[st(tr[m])], frac)
        t = tr.tidx.values
        scores.append(min(p[t == i].mean() for i in range(T)))
    return KGRID[int(np.argmax(scores))]

final = []
for name, (trs, tes) in SETTINGS.items():
    for frac in BUDGETS:
        base = cv_baselines(trs, tes, frac)
        SNb = {b: cluster_sums(tes, p) for b, p in base.items()}
        C = SNb["SE top-B"][0].shape[0]
        Wb = rs.multinomial(C, np.ones(C) / C, size=NBOOT).astype(float)
        bm = {b: met(*SNb[b]) for b in SNb}; bmb = {b: met(*SNb[b], Wb) for b in SNb}
        p = np.full(len(df), np.nan); chosen = []
        for k in range(NFOLD):
            tr = df[trs & (df.fold != k).values]; m = tes & (df.fold == k).values
            kap = choose_kappa(tr, frac); chosen.append(kap)
            st, pi = fit_pi(tr, frac, 1.0, kap, "coarse (15 strata)")
            p[m] = scale_alloc(pi[st(df[m])], frac)
        S, N = cluster_sums(tes, p); D, o = met(S, N); Db, ob = met(S, N, Wb)
        omax = max(max(bm[b][1] for b in bm), frac)
        W0 = max(frontier(bm[b][0][None], np.array([bm[b][1]]), frac, np.array([min(o, omax)]))[0] for b in bm)
        omax_b = np.maximum(np.max([bmb[b][1] for b in bmb], 0), frac)
        Wbs = np.max([frontier(bmb[b][0], bmb[b][1], frac, np.minimum(ob, omax_b)) for b in bmb], 0)
        d = Db.min(1) - Wbs; lo, hi = np.percentile(d, [2.5, 97.5])
        wlo, whi = np.percentile(Db.min(1), [2.5, 97.5])
        final.append(dict(setting=name, budget=frac, kappas=chosen, overall=o, worst=D.min(), worst_lo=wlo, worst_hi=whi,
                          frontier=W0, margin=D.min() - W0, lo=lo, hi=hi, p=(d <= 0).mean(),
                          **{t: D[i] for i, t in enumerate(TYPES)}))
        out(f"  {name:12s} {int(frac*100):>2d}%  kappa per fold {chosen}  overall {o:.3f}  worst {D.min():.3f} "
            f"| frontier {W0:.3f} | margin {D.min()-W0:+.3f} [{lo:+.3f}, {hi:+.3f}] p={(d <= 0).mean():.3f}")
pd.DataFrame(final).to_csv(os.path.join(OUT, "final_gate2.csv"), index=False)
open(os.path.join(OUT, "robust_allocation_report.txt"), "w").write("\n".join(LOG))
