"""Informed-judge decisions table (post hoc): replace the judge score on each blurred step by its limit-revealed score.

Every other step keeps its original judge score, since its input already states the true limits. Feed the result to
robust_allocation_lp.py and policy_selection.py like any decisions table.
Usage: python build_informed_table.py DECISIONS_TABLE.csv ABLATION_SCORES.csv ENV OUT.csv
  ABLATION_SCORES.csv: ablation_scores.csv written by judge_ablation_analysis.py; ENV: restaurant or errands
"""
import sys
import pandas as pd

table, scores, env, out = sys.argv[1:5]
T = pd.read_csv(table); A = pd.read_csv(scores)
A = A[A.env == env].assign(model=lambda d: d.model.str.lower())
rev = A.set_index(["model", "seed", "task"]).revealed
key = pd.MultiIndex.from_arrays([T.model.str.lower(), T.seed, T.task])
m = (T.condition == "accidental").values & key.isin(rev.index)
T.loc[m, "judge"] = rev.reindex(key[m]).values
assert int(m.sum()) == len(A), f"matched {int(m.sum())} of {len(A)} blurred steps"
T.to_csv(out, index=False)
print(f"{env}: judge replaced on {int(m.sum())} blurred steps -> {out}")
