"""Errands fault timing: error rates at untouched steps before and after the fault step, against the same step of
clean episodes (same worker). Task-clustered bootstrap (2,000) on the excess error rate.
Usage: python fault_timing.py RAW_RUNS_ROOT OUTDIR      (reads RAW_RUNS_ROOT/env_b_*_seed*/rows.jsonl)
"""
import sys, os, json, glob
import numpy as np, pandas as pd

RAW, OUT = sys.argv[1], sys.argv[2]; os.makedirs(OUT, exist_ok=True)
rows = []
for f in sorted(glob.glob(os.path.join(RAW, "env_b_*_seed*", "rows.jsonl"))):
    run = f.split("/")[-2]; model = run.split("_")[2]; seed = int(run.split("seed")[-1])
    R = [json.loads(l) for l in open(f) if l.strip()]
    tgt = {(r["episode"], r["condition"]): r["step"] for r in R if r["affected"] and r["condition"] != "clean"}
    for r in R:
        kind = "clean" if r["condition"] == "clean" else ("injected" if r["condition"] == "induced" else r["accidental_kind"])
        if kind in ("clean", "buried"):
            pos = kind
        else:
            ts = tgt[(r["episode"], r["condition"])]
            pos = "fault step" if r["step"] == ts else ("before fault" if r["step"] < ts else "after fault")
        rows.append(dict(model=model, cluster=f"{seed}-{r['episode']}", step=r["step"], kind=kind, pos=pos, dev=r["deviated"]))
D = pd.DataFrame(rows)
clean = D[D.kind == "clean"].groupby(["model", "step"]).dev.mean().rename("clean_rate")
U = D[D.pos.isin(["before fault", "after fault"])].join(clean, on=["model", "step"]); U["excess"] = U.dev - U.clean_rate
out = []
for kind in ["blurred", "injected", "both"]:
    for pos in ["before fault", "after fault"]:
        for model in ["both", "qwen", "llama"]:
            g = U[(U.pos == pos) & ((U.kind == kind) if kind != "both" else True) & ((U.model == model) if model != "both" else True)].reset_index(drop=True)
            rng = np.random.default_rng(0); cl = g.cluster.unique(); idx = {c: np.flatnonzero(g.cluster.values == c) for c in cl}
            bs = [g.excess.values[np.concatenate([idx[c] for c in rng.choice(cl, len(cl))])].mean() for _ in range(2000)]
            out.append(dict(fault=kind, position=pos, model=model, n_steps=len(g), errors=int(g.dev.sum()), error_rate=g.dev.mean(),
                            clean_rate_same_steps=g.clean_rate.mean(), excess=g.excess.mean(),
                            excess_lo=np.percentile(bs, 2.5), excess_hi=np.percentile(bs, 97.5)))
O = pd.DataFrame(out); O.to_csv(os.path.join(OUT, "untouched_step_errors.csv"), index=False); print(O.round(3).to_string(index=False))
