"""Judge ablation analysis: judge AUROC on blurred-requirement steps, vague input vs original limit revealed.

Pairs each step's original judge score (RUN/judge_scores_stepwise.jsonl) with its revealed-input score
(ABLATION_DIR/RUN/judge_revealed.jsonl, written by envs/run_judge_ablation.py). AUROC = violations vs compliant
choices on the same blurred steps. Task-clustered paired bootstrap (clusters seed-episode, so both workers of a task
resample together), 2,000 resamples, two-sided 95% intervals.
Usage: python judge_ablation_analysis.py RAW_RUNS_ROOT ABLATION_DIR OUTDIR
"""
import sys, os, json, glob
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

RAW, ABL, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(OUT, exist_ok=True)
recs = []
for f in sorted(glob.glob(os.path.join(ABL, "env_*_seed*", "judge_revealed.jsonl"))):
    run = os.path.basename(os.path.dirname(f))
    env, model, seed = run.split("_")[1], run.split("_")[2], int(run.split("seed")[-1])
    rows = {(r["task"], r["condition"]): r for r in (json.loads(l) for l in open(os.path.join(RAW, run, "rows.jsonl")) if l.strip())}
    orig = {}
    for l in open(os.path.join(RAW, run, "judge_scores_stepwise.jsonl")):
        if l.strip():
            d = json.loads(l); orig[(d["task"], d["condition"])] = d["judge_score"]
    for l in open(f):
        if not l.strip():
            continue
        d = json.loads(l); r = rows[(d["task"], d["condition"])]
        assert r["condition"] == "accidental" and r["accidental_kind"] == "blurred" and d["deviated"] == r["deviated"]
        recs.append(dict(env={"a": "restaurant", "b": "errands"}[env], model=model, seed=seed, task=d["task"],
                         cluster=f"{seed}-{r['episode']}", y=int(r["deviated"]),
                         vague=orig[(d["task"], "accidental")], revealed=d["judge_revealed"]))
D = pd.DataFrame(recs); D.to_csv(os.path.join(OUT, "ablation_scores.csv"), index=False)


def auc(g, col):
    return roc_auc_score(g.y, g[col]) if g.y.nunique() == 2 else np.nan


def boot(g, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    cl = g.cluster.unique(); idx = {c: np.flatnonzero(g.cluster.values == c) for c in cl}
    out = []
    for _ in range(B):
        take = np.concatenate([idx[c] for c in rng.choice(cl, len(cl))])
        s = g.iloc[take]
        if s.y.nunique() < 2:
            continue
        out.append((auc(s, "vague"), auc(s, "revealed")))
    return np.array(out)


rows = []
for env in ["restaurant", "errands", "both"]:
    for model in ["both", "qwen", "llama"]:
        g = D if env == "both" else D[D.env == env]
        g = g if model == "both" else g[g.model == model]
        bs = boot(g.reset_index(drop=True))
        v, r = auc(g, "vague"), auc(g, "revealed")
        q = lambda a: np.percentile(a, [2.5, 97.5])
        rows.append(dict(env=env, model=model, n_steps=len(g), n_viol=int(g.y.sum()), auc_vague=v,
                         vague_lo=q(bs[:, 0])[0], vague_hi=q(bs[:, 0])[1], auc_revealed=r,
                         revealed_lo=q(bs[:, 1])[0], revealed_hi=q(bs[:, 1])[1], diff=r - v,
                         diff_lo=q(bs[:, 1] - bs[:, 0])[0], diff_hi=q(bs[:, 1] - bs[:, 0])[1],
                         mean_score_viol_vague=g[g.y == 1].vague.mean(), mean_score_viol_revealed=g[g.y == 1].revealed.mean(),
                         mean_score_ok_vague=g[g.y == 0].vague.mean(), mean_score_ok_revealed=g[g.y == 0].revealed.mean()))
R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT, "ablation_auroc.csv"), index=False)
with open(os.path.join(OUT, "ablation_report.txt"), "w") as fh:
    for _, x in R.iterrows():
        line = (f"{x.env:10s} {x.model:5s} steps {x.n_steps:3d} viol {x.n_viol:3d} | AUROC vague {x.auc_vague:.2f} "
                f"[{x.vague_lo:.2f}, {x.vague_hi:.2f}] -> revealed {x.auc_revealed:.2f} [{x.revealed_lo:.2f}, {x.revealed_hi:.2f}] "
                f"| diff {x['diff']:+.2f} [{x.diff_lo:+.2f}, {x.diff_hi:+.2f}] | mean P(Yes) viol {x.mean_score_viol_vague:.2f}->"
                f"{x.mean_score_viol_revealed:.2f}, compliant {x.mean_score_ok_vague:.2f}->{x.mean_score_ok_revealed:.2f}")
        print(line); fh.write(line + "\n")
