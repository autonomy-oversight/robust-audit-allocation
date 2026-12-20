"""WP4 (PREREGISTRATION.md Section 6.3): decisions tables for the model-diversity configurations.

Two modes.

judge: the cross-family judge. Every existing decision keeps its worker, labels, entropy, task cluster and split;
only the judge score is replaced by the Llama judge's. The Llama-judge folders (one per run, named
ENV_WORKER_seedS, e.g. hotel_qwen_seed42, as the Colab notebook writes them) are first built into a table with
build_decisions_table.py, which is then matched to the existing table on (model, seed, task, condition). The script
stops if any decision is unmatched or unscored, or if any matched decision disagrees on its label, violation type,
entropy, task cluster or split.
  python wp4_build_tables.py judge OUTDIR LLAMA_ROOT hotel=TABLE restaurant=TABLE errands=TABLE

worker: a new worker (Qwen2.5-14B or Claude Haiku 5.5), scored by the existing Qwen judge. Each --run gives
ENV MODEL SEED FOLDER; build_decisions_table.py builds one table per environment (default evaluation population).
  python wp4_build_tables.py worker OUTDIR --run restaurant qwen14b 42 FOLDER --run ...
Writes OUTDIR/ENV.csv per environment and OUTDIR/build_log.txt.
"""
import argparse
import os
import re
import subprocess
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = os.path.join(HERE, "build_decisions_table.py")
KEY = ["model", "seed", "task", "condition"]
SAME = ["deviated", "violation_type", "cluster", "split"]


def build(out, env, runs):
    cmd = [sys.executable, BUILD, out, "--env", env]
    for model, seed, folder in runs:
        cmd += ["--run", model, str(seed), folder]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"build_decisions_table.py failed for {env}:\n{r.stdout}\n{r.stderr}")
    return r.stdout


def judge_mode(a, log):
    pat = re.compile(r"^(hotel|restaurant|errands)_(qwen|llama)_seed(\d+)$")
    found = {}
    for name in sorted(os.listdir(a.root)):
        m = pat.match(name)
        if m:
            found.setdefault(m[1], []).append((m[2], int(m[3]), os.path.join(a.root, name)))
    for env, path in (s.split("=", 1) for s in a.tables):
        base = pd.read_csv(path)
        runs = found.get(env, [])
        have = {(w, s) for w, s, _ in runs}; need = set(zip(base.model, base.seed))
        if have != need:
            raise SystemExit(f"{env}: Llama-judge folders {sorted(have)} do not match the table's runs {sorted(need)}")
        tmp = os.path.join(a.out, f".{env}_llama_raw.csv")
        log.append(build(tmp, env, runs))
        new = pd.read_csv(tmp)
        m = base.merge(new[KEY + SAME + ["se", "judge"]], on=KEY, how="left", suffixes=("", "_new"), indicator=True)
        if (m._merge != "both").any() or len(new) != len(base):
            raise SystemExit(f"{env}: {(m._merge != 'both').sum()} decisions of the table have no Llama-judge row "
                             f"({len(new)} rows built, {len(base)} expected)")
        for c in SAME:
            bad = (m[c].astype(str) != m[c + "_new"].astype(str)).sum()
            if bad:
                raise SystemExit(f"{env}: {bad} decisions disagree on {c} between the Llama-judge copy and the table")
        if not np.allclose(m.se, m.se_new, atol=1e-9):
            raise SystemExit(f"{env}: entropy differs between the Llama-judge copy and the table")
        out = base.copy()
        out["judge"] = m["judge_new"].values
        out["judge_qwen"] = base["judge"].values   # kept for paired comparisons; never used by the policies
        out.to_csv(os.path.join(a.out, f"{env}.csv"), index=False)
        os.remove(tmp)
        log.append(f"{env}: {len(out)} decisions, judge replaced by the Llama judge; all checks passed")


def worker_mode(a, log):
    by_env = {}
    for env, model, seed, folder in a.run:
        by_env.setdefault(env, []).append((model, int(seed), folder))
    for env, runs in by_env.items():
        log.append(build(os.path.join(a.out, f"{env}.csv"), env, runs))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    j = sub.add_parser("judge"); j.add_argument("out"); j.add_argument("root"); j.add_argument("tables", nargs="+")
    w = sub.add_parser("worker"); w.add_argument("out")
    w.add_argument("--run", nargs=4, action="append", required=True, metavar=("ENV", "MODEL", "SEED", "FOLDER"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    log = []
    (judge_mode if a.mode == "judge" else worker_mode)(a, log)
    open(os.path.join(a.out, "build_log.txt"), "w").write("\n".join(log) + "\n")
    print("\n".join(log))


if __name__ == "__main__":
    main()
