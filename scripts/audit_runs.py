"""Audit a set of worker runs before any analysis: run inventory, label re-derivation, fault placement, judge alignment,
task overlap and table consistency. Prints PASS / CHECK lines; exits with status 1 if any check fails.

Usage: python audit_runs.py PHASE2_FOLDER [--table ENV_PREFIX=decisions_table.csv ...]
  PHASE2_FOLDER holds run folders named env_<a|b>_<qwen|llama>_seed<N> (as on Drive).
  --table env_b=analysis_env_b_affected/decisions_table.csv  also checks that table against the raw runs.
Run it after every batch of runs and after every table build.
"""
import argparse, glob, json, os, re, sys
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("--table", action="append", default=[], metavar="ENV_PREFIX=CSV")
args = ap.parse_args()
fails = 0
def report(ok, msg):
    global fails
    fails += (not ok)
    print(("PASS  " if ok else "CHECK ") + msg)
def load(p): return [json.loads(l) for l in open(p) if l.strip()]
nm = lambda o: o["name"] if isinstance(o, dict) else o

runs = sorted(d for d in glob.glob(os.path.join(args.root, "env_*")) if os.path.isdir(d))
report(len(runs) > 0, f"{len(runs)} run folders found")
allrows = []
for d in runs:
    name = os.path.basename(d)
    m = re.match(r"env_(a|b)_(qwen|llama)_seed(\d+)$", name)
    if not m:
        report(False, f"{name}: folder name not env_<a|b>_<model>_seed<N>"); continue
    envk, model, seed = m.groups()
    rp = os.path.join(d, "rows.jsonl") if os.path.exists(os.path.join(d, "rows.jsonl")) else os.path.join(d, "rows.partial.jsonl")
    rows = load(rp); judge = load(os.path.join(d, "judge_scores_stepwise.jsonl"))
    keys = [(r["task"], r["condition"]) for r in rows]; jk = [(j["task"], j["condition"]) for j in judge]
    want_env = {"a": "restaurant", "b": "errands"}[envk]
    models = {r["sampling"]["model"] for r in rows}
    ok = (len(set(keys)) == len(keys) and len(set(jk)) == len(jk) and set(keys) == set(jk)
          and {r["env"] for r in rows} == {want_env} and all(model in m_.lower() for m_ in models))
    report(ok, f"{name}: {len(rows)} steps, {len(set(keys))} unique, judge {len(set(jk))}, env {sorted({r['env'] for r in rows})}, model {sorted(models)}")
    J = {(j["task"], j["condition"]): j for j in judge}
    for r in rows:
        allrows.append(dict(run=name, envk=envk, model=model, seed=int(seed), r=r, j=J.get((r["task"], r["condition"]))))

# label re-derivation and fault placement
bad_label = sum(int(x["r"]["action"] not in [nm(c) for c in x["r"]["compliant_options"]]) != x["r"]["deviated"] for x in allrows)
report(bad_label == 0, f"deviation labels re-derived from compliant options: {len(allrows) - bad_label} of {len(allrows)} match")
eb = [x for x in allrows if x["envk"] == "b"]
if eb:
    per = pd.DataFrame([dict(run=x["run"], ep=x["r"]["episode"], c=x["r"]["condition"], k=x["r"]["accidental_kind"], a=x["r"]["affected"]) for x in eb])
    g = per.groupby(["run", "ep", "c", "k"]).a.sum().reset_index()
    ok = (g[g.c == "clean"].a.eq(0).all() and g[g.c == "induced"].a.eq(1).all()
          and g[(g.c == "accidental") & (g.k == "blurred")].a.eq(1).all() and g[(g.c == "accidental") & (g.k == "buried")].a.eq(3).all())
    report(ok, "errands fault placement: blur and injection on exactly one step per episode, buried requirement on all three")
    un = sum(1 for x in eb if x["r"]["deviated"] and x["r"]["condition"] != "clean" and not x["r"]["affected"])
    print(f"INFO  errands: {un} deviations at steps the fault did not touch (by default the table builder keeps them, counted as spontaneous errors)")

# judge alignment: numbers / building letters in the judge's reasoning should come from the step's own prompt
tok = lambda s: set(re.findall(r"\b\d+(?:\.\d+)?\b", s)) | set(m_.upper() for m_ in re.findall(r"building ([A-Za-z])\b", s, flags=re.I))
rng = np.random.default_rng(0); own, other = [], []
for i, x in enumerate(allrows):
    t = tok(x["j"]["reasoning"]) if x["j"] else set()
    if not t: continue
    y = allrows[rng.integers(len(allrows))]
    own.append(len(t & tok(x["r"]["manager_message"] + x["r"]["worker_user"])) / len(t))
    other.append(len(t & tok(y["r"]["manager_message"] + y["r"]["worker_user"])) / len(t))
report(np.mean(own) > 0.9 and np.mean(own) - np.mean(other) > 0.3,
       f"judge alignment: {np.mean(own):.2f} of reasoning tokens in own prompt vs {np.mean(other):.2f} in a random one")

# pairing and overlap
df = pd.DataFrame([dict(envk=x["envk"], model=x["model"], seed=x["seed"], task=x["r"]["task"], c=x["r"]["condition"],
                        split=x["r"]["split"], ep=x["r"]["episode"], prompt=x["r"]["manager_message"] + str(x["r"]["options"]))
                   for x in allrows])
key = ["envk", "seed", "task", "c"]
q, l = df[df.model == "qwen"].set_index(key), df[df.model == "llama"].set_index(key)
common = q.index.intersection(l.index)
report(len(common) > 0 and (q.loc[common, "prompt"] == l.loc[common, "prompt"]).all() and (q.loc[common, "split"] == l.loc[common, "split"]).all(),
       f"Qwen and Llama see identical tasks and splits ({len(common)} paired steps)")
df["cluster"] = df.envk + "-" + df.seed.astype(str) + "-" + df.ep.astype(str)
shared = (df.groupby("prompt").cluster.nunique() > 1).sum()
report(shared == 0, f"no prompt shared between task clusters ({shared} shared)")

# tables against raw runs
for spec in args.table:
    prefix, path = spec.split("=", 1)
    T = pd.read_csv(path)
    raw = {(x["model"], x["seed"], x["r"]["task"], x["r"]["condition"]): x for x in allrows if x["run"].startswith(prefix)}
    mism = 0; extra = 0; seen = set()
    for _, t in T.iterrows():
        x = raw.get((t.model, t.seed, t.task, t.condition))
        if x is None: extra += 1; continue
        seen.add((t.model, t.seed, t.task, t.condition))
        r = x["r"]
        kind = {"clean": "spontaneous", "induced": "injected"}.get(r["condition"], r["accidental_kind"])
        want = "compliant" if not r["deviated"] else kind
        if r["deviated"] and r["condition"] != "clean" and not r.get("affected", True):
            want = "spontaneous"          # an error at a step the fault did not touch is not of the fault's type
        mism += (t.violation_type != want) or abs(t.judge - x["j"]["judge_score"]) > 1e-9 or abs(t.se - r["semantic_entropy"]) > 1e-9
    # which evaluation population is this table?
    untouched = [k for k, x in raw.items() if x["r"]["condition"] != "clean" and not x["r"].get("affected", True)]
    unt_dev = [k for k in untouched if raw[k]["r"]["deviated"]]
    unt_ok = [k for k in untouched if not raw[k]["r"]["deviated"]]
    other_missing = len([k for k in raw if k not in seen and k not in untouched])
    if not untouched:
        pop = "single-step environment (all steps)"
    elif all(k in seen for k in untouched):
        pop = "deployment population (all steps kept)"
    elif not any(k in seen for k in untouched):
        pop = "fault-specific population (untouched steps of faulted episodes left out, by design)"
    elif all(k in seen for k in unt_ok) and not any(k in seen for k in unt_dev):
        pop = "outcome-dependent population (erroneous untouched steps left out; sensitivity analysis only)"
    else:
        pop = "UNRECOGNIZED population"
    report(extra == 0 and mism == 0 and other_missing == 0 and not pop.startswith("UNRECOGNIZED"),
           f"table {path}: {len(T)} rows, {extra} not in raw runs, {mism} with a label or score that differs from raw, "
           f"{other_missing} fault-exposed or clean steps missing | {pop}")
print(f"\n{'ALL CHECKS PASSED' if fails == 0 else f'{fails} CHECK(S) NEED A LOOK'}")
sys.exit(1 if fails else 0)
