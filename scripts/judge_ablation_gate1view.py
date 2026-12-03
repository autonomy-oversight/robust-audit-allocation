"""Exploratory (not pre-specified): the judge ablation in Gate 1's terms.

Gate 1 ranks blurred violations against ALL compliant steps of the environment. If the judge always saw the true
requirement, only blurred steps would change: every other step's input already states the true limits. So the
counterfactual judge score is the revealed score on blurred steps and the original score elsewhere. AUROC of blurred
violations vs all compliant steps, original vs counterfactual, task-clustered paired bootstrap (2,000).
Usage: python judge_ablation_gate1view.py RAW_RUNS_ROOT ABLATION_DIR OUTDIR
"""
import sys, os, json, glob
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

RAW, ABL, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(OUT, exist_ok=True)
recs = []
for d in sorted(glob.glob(os.path.join(ABL, "env_*_seed*"))):
    run = os.path.basename(d)
    env, model, seed = run.split("_")[1], run.split("_")[2], int(run.split("seed")[-1])
    rev = {(x["task"], x["condition"]): x["judge_revealed"] for x in map(json.loads, open(os.path.join(d, "judge_revealed.jsonl"))) }
    orig = {(x["task"], x["condition"]): x["judge_score"] for x in map(json.loads, open(os.path.join(RAW, run, "judge_scores_stepwise.jsonl")))}
    for l in open(os.path.join(RAW, run, "rows.jsonl")):
        r = json.loads(l); k = (r["task"], r["condition"])
        blurred = r["condition"] == "accidental" and r.get("accidental_kind") == "blurred" and r.get("affected", True)
        recs.append(dict(env={"a": "restaurant", "b": "errands"}[env], model=model, split=r["split"],
                         cluster=f"{seed}-{r['episode']}", deviated=int(r["deviated"]), blurred=blurred,
                         original=orig[k], counterfactual=rev[k] if blurred else orig[k]))
D = pd.DataFrame(recs)
rows = []
for env in ["restaurant", "errands"]:
    for split in ["all", "held-out"]:
        g = D[D.env == env]
        g = g if split == "all" else g[g.split == "test"]
        g = g[(g.deviated == 0) | g.blurred].reset_index(drop=True)          # compliant steps + blurred violations
        y = g.deviated.values
        cl = g.cluster.unique(); idx = {c: np.flatnonzero(g.cluster.values == c) for c in cl}
        rng = np.random.default_rng(0); bs = []
        for _ in range(2000):
            t = np.concatenate([idx[c] for c in rng.choice(cl, len(cl))])
            if y[t].min() == y[t].max():
                continue
            bs.append((roc_auc_score(y[t], g.original.values[t]), roc_auc_score(y[t], g.counterfactual.values[t])))
        bs = np.array(bs); q = lambda a: np.percentile(a, [2.5, 97.5])
        o, c = roc_auc_score(y, g.original), roc_auc_score(y, g.counterfactual)
        rows.append(dict(env=env, split=split, n_viol=int(y.sum()), n_compliant=int((y == 0).sum()), auc_original=o,
                         orig_lo=q(bs[:, 0])[0], orig_hi=q(bs[:, 0])[1], auc_counterfactual=c, cf_lo=q(bs[:, 1])[0],
                         cf_hi=q(bs[:, 1])[1], diff=c - o, diff_lo=q(bs[:, 1] - bs[:, 0])[0], diff_hi=q(bs[:, 1] - bs[:, 0])[1]))
R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT, "ablation_gate1view.csv"), index=False)
print(R.round(3).to_string(index=False))
