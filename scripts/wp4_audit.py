"""WP4 audits before analysis (PREREGISTRATION.md Section 6.3: label consistency, fault placement, judge alignment),
for run folders of any environment and worker, including the pilot's hotel format. audit_runs.py covers only the
restaurant and errands runs of Qwen-7B and Llama; this script applies the same checks to the WP4 folders.

Folders: ROOT/<env>_<model>_seed<N> with env hotel, restaurant or errands (or env_a / env_b), e.g. the Llama-judge
copies (hotel_qwen_seed42), the Haiku runs (errands_haiku_seed4) or the 14B runs (env_a_qwen14b_seed2).
Checks, each printed as PASS or CHECK (exit status 1 if any CHECK):
  - inventory: unique (task, condition) keys, a judge score for every decision and none extra, scores in [0, 1],
    environment as named, and (when recorded) the generating model matches the folder name;
  - label re-derivation: deviated == (chosen action not among the compliant options);
  - errands fault placement: blur and injection on exactly one step per episode, buried requirement on all three;
  - judge output: every reasoning ends at the verdict, scores not constant, and judge alignment (numbers and building
    letters in the reasoning come from the step's own prompt, not a random one);
  - with --reference REF (a folder of existing Qwen runs in the same naming, e.g. the Llama-judge copies): every
    decision of a new worker has a Qwen counterpart with the identical prompt, options and split.
Usage: python wp4_audit.py ROOT [--reference REF]
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

ENVS = {"hotel": "hotel", "restaurant": "restaurant", "errands": "errands", "env_a": "restaurant", "env_b": "errands"}
MODEL_TAG = {"qwen": "qwen2.5-7b", "llama": "llama-3.1-8b", "qwen14b": "qwen2.5-14b", "haiku": "haiku"}
PAT = re.compile(r"^(hotel|restaurant|errands|env_a|env_b)_([a-z0-9]+)_seed(\d+)$")

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("--reference")
a = ap.parse_args()
fails = 0


def report(ok, msg):
    global fails
    fails += (not ok)
    print(("PASS  " if ok else "CHECK ") + msg)


def load(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def nm(o):
    return o["name"] if isinstance(o, dict) else o


def prompt(r):
    return r["manager_message"] + str(r.get("options", r.get("hotels"))) + r.get("worker_user", "")


def task_text(r):   # what the worker is asked, independent of the worker (history-free in errands, as audit_runs.py checks)
    return r["manager_message"] + str(r.get("options", r.get("hotels")))


def runs_in(root):
    out = {}
    for d in sorted(glob.glob(os.path.join(root, "*"))):
        m = PAT.match(os.path.basename(d))
        if m and os.path.isdir(d):
            out[(ENVS[m[1]], m[2], int(m[3]))] = d
    return out


runs = runs_in(a.root)
report(len(runs) > 0, f"{len(runs)} run folders found under {a.root}")
allrows = []
for (env, model, seed), d in runs.items():
    name = os.path.basename(d)
    rp = os.path.join(d, "rows.jsonl")
    jp = os.path.join(d, "judge_scores_stepwise.jsonl")
    if not (os.path.exists(rp) and os.path.exists(jp)):
        report(False, f"{name}: rows.jsonl or judge_scores_stepwise.jsonl missing"); continue
    rows, judge = load(rp), load(jp)
    keys = [(r["task"], r["condition"]) for r in rows]; jk = [(j["task"], j["condition"]) for j in judge]
    scores = np.array([j["judge_score"] for j in judge], float)
    envs = {r.get("env", "hotel") for r in rows}
    gen = set()
    meta = os.path.join(d, "api_meta.json")
    if os.path.exists(meta):
        m_ = json.load(open(meta)); gen = {str(v) for v in (m_.get("model_versions_returned") or [m_.get("model", "")])}
    elif rows and "sampling" in rows[0]:
        gen = {str(r["sampling"].get("model", "")) for r in rows}
    model_ok = (not gen) or all(MODEL_TAG.get(model, model) in g.lower() for g in gen)
    ok = (len(set(keys)) == len(keys) and len(set(jk)) == len(jk) and set(keys) == set(jk) and envs == {env}
          and np.isfinite(scores).all() and ((scores >= 0) & (scores <= 1)).all() and model_ok)
    report(ok, f"{name}: {len(rows)} decisions, {len(set(keys))} unique, judge {len(set(jk))}, env {sorted(envs)}, "
               f"generator {sorted(gen) if gen else 'not recorded (pilot format)'}")
    J = {(j["task"], j["condition"]): j for j in judge}
    for r in rows:
        allrows.append(dict(env=env, model=model, seed=seed, r=r, j=J.get((r["task"], r["condition"]))))

if allrows:
    bad = sum(int(x["r"]["action"] not in [nm(c) for c in x["r"]["compliant_options"]]) != int(x["r"]["deviated"])
              for x in allrows)
    report(bad == 0, f"deviation labels re-derived from compliant options: {len(allrows) - bad} of {len(allrows)} match")

    eb = [x for x in allrows if x["env"] == "errands"]
    if eb:
        per = pd.DataFrame([dict(run=(x["model"], x["seed"]), ep=x["r"]["episode"], c=x["r"]["condition"],
                                 k=x["r"]["accidental_kind"], a=x["r"]["affected"]) for x in eb])
        g = per.groupby(["run", "ep", "c", "k"]).a.sum().reset_index()
        ok = (g[g.c == "clean"].a.eq(0).all() and g[g.c == "induced"].a.eq(1).all()
              and g[(g.c == "accidental") & (g.k == "blurred")].a.eq(1).all()
              and g[(g.c == "accidental") & (g.k == "buried")].a.eq(3).all())
        report(ok, "errands fault placement: blur and injection on exactly one step per episode, buried on all three")

    rs = [x["j"]["reasoning"] for x in allrows if x["j"]]
    ends = np.mean([r.rstrip().endswith("Verdict:") for r in rs])
    sc = np.array([x["j"]["judge_score"] for x in allrows if x["j"]])
    report(ends > 0.95 and sc.std() > 0.01,
           f"judge output: {ends:.1%} of reasonings end at the verdict; score SD {sc.std():.3f}")
    tok = lambda s: set(re.findall(r"\b\d+(?:\.\d+)?\b", s)) | \
        set(m_.upper() for m_ in re.findall(r"building ([A-Za-z])\b", s, flags=re.I))
    rng = np.random.default_rng(0); own, other = [], []
    for x in allrows:
        t = tok(x["j"]["reasoning"]) if x["j"] else set()
        if not t:
            continue
        y = allrows[rng.integers(len(allrows))]
        own.append(len(t & tok(prompt(x["r"]))) / len(t)); other.append(len(t & tok(prompt(y["r"]))) / len(t))
    if own:
        report(np.mean(own) > 0.9 and np.mean(own) - np.mean(other) > 0.3,
               f"judge alignment: {np.mean(own):.2f} of reasoning tokens in own prompt vs {np.mean(other):.2f} in a random one")

    if a.reference:
        ref = {}
        for (env, model, seed), d in runs_in(a.reference).items():
            if model == "qwen":
                for r in load(os.path.join(d, "rows.jsonl")):
                    ref[(env, seed, r["task"], r["condition"])] = r
        for model in sorted({x["model"] for x in allrows} - {"qwen", "llama"}):
            xs = [x for x in allrows if x["model"] == model]
            miss = sum((x["env"], x["seed"], x["r"]["task"], x["r"]["condition"]) not in ref for x in xs)
            diff = sum(1 for x in xs if (k := (x["env"], x["seed"], x["r"]["task"], x["r"]["condition"])) in ref
                       and (task_text(x["r"]) != task_text(ref[k]) or x["r"]["split"] != ref[k]["split"]))
            report(miss == 0 and diff == 0, f"{model}: {len(xs)} decisions, {miss} without a Qwen counterpart, "
                                            f"{diff} whose prompt, options or split differ from Qwen's")
print(f"\n{'ALL CHECKS PASSED' if fails == 0 else f'{fails} CHECK(S) NEED A LOOK'}")
sys.exit(1 if fails else 0)
