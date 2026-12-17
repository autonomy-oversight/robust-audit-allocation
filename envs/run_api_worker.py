"""Worker runs through the Anthropic API (Claude Haiku 5.5) for the TMLR extension (PREREGISTRATION.md, Section 6.3).

The environments are NOT reimplemented here. This script runs the original worker code unchanged
(run_env_worker.py for restaurant and errands, the pilot's part2_toy_semantic_entropy.py for hotel) with a
backend that answers from a local cache of API responses:

  1. Run the worker loop. Every prompt not yet in the cache is recorded as pending (prompts that depend on a
     pending answer are skipped).
  2. Send the pending prompts to the API: one answer at temperature 0 and N samples at the sampling temperature.
  3. Repeat until nothing is pending (1 round for hotel and restaurant, 3 for errands, whose later steps depend on
     the worker's earlier answers), then run the loop once more into OUT.

So prompts, task streams, labels and the output format are identical to the open-model runs.

  --api batch   Message Batches API (50% discount; most batches finish within an hour)
  --api direct  standard API, a few parallel requests (for the 50-decision pilot)
  --api mock    no API calls: the original mock workers answer (dry run, numbers meaningless)

Needs ANTHROPIC_API_KEY in the environment (not for --api mock), the anthropic package, and the pilot repo on
PYTHONPATH. Writes OUT/rows.jsonl and OUT/summary.txt as the other worker scripts do, plus OUT/api_cache.jsonl
(every API response, resumable), OUT/api_log.jsonl (batch ids, model versions, token usage) and OUT/api_meta.json.

Examples:
  python run_api_worker.py --env restaurant --seed 42 --tasks 50 --api direct --out OUT   # pilot (discard after)
  python run_api_worker.py --env errands --seed 42 --tasks 50 --api batch --out OUT
  python run_api_worker.py --env hotel --seed 42 --tasks 150 --api batch --out OUT
"""
import argparse
import contextlib
import hashlib
import io
import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

PENDING = "__PENDING__"
_ORIGINAL_MOCKS = {}   # the original mock workers, saved before run_loop patches them (used by --api mock)
PRICES = {"batch": (0.05, 0.25), "direct": (0.10, 0.50)}   # Haiku 5.5, USD per million tokens (prompts < 100k)


def key_of(system, user, occurrence=0):
    """Cache key of a prompt. `occurrence` counts repeats of the same prompt within one pass of the loop (e.g. the
    same first step in two conditions), so each row gets its own samples, as in the open-model runs."""
    return hashlib.sha256((system + "\x00" + user + "\x00" + str(occurrence)).encode()).hexdigest()[:40]


class Cache:
    def __init__(self, path):
        self.path = Path(path); self.d = {}
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                if line.strip():
                    r = json.loads(line); self.d[r["key"]] = r

    def add(self, key, greedy, samples, model):
        r = {"key": key, "greedy": greedy, "samples": samples, "model": model}
        self.d[key] = r
        with self.path.open("a") as f:
            f.write(json.dumps(r) + "\n")


class CachedBackend:
    """Answers from the cache; records missing prompts as pending."""
    def __init__(self, cache, pending):
        self.cache, self.pending, self.seen = cache, pending, {}

    def generate(self, system, user, n, temperature, top_p=None, top_k=None, greedy_too=True):
        base = key_of(system, user)
        occ = self.seen.get(base, 0); self.seen[base] = occ + 1
        k = key_of(system, user, occ)
        if k in self.cache.d:
            r = self.cache.d[k]
            return r["greedy"], r["samples"][:n]
        if PENDING not in user:          # a prompt built on a pending answer is not sent
            self.pending[k] = (system, user, n, temperature)
        return PENDING, [PENDING] * n


def run_loop(env, args, out, backend):
    """Run the original worker main() with the given backend, quietly, into folder `out`."""
    shutil.rmtree(out, ignore_errors=True)
    if env == "hotel":
        import part2_toy_semantic_entropy as mod
        _ORIGINAL_MOCKS.setdefault("hotel", mod.MockBackend)
        mod.MockBackend = lambda *a, **k: backend
        argv = ["part2", "--backend", "mock", "--model", args.model, "--seed", str(args.seed),
                "--tasks", str(args.tasks), "--samples", str(args.samples),
                "--temperature", str(args.temperature), "--out", str(out)]
    else:
        import run_env_worker as mod
        _ORIGINAL_MOCKS.setdefault("env", mod.MockWorker)
        mod.MockWorker = lambda *a, **k: backend
        argv = ["run_env_worker", "--env", env, "--backend", "mock", "--model", args.model,
                "--seed", str(args.seed), "--tasks", str(args.tasks), "--samples", str(args.samples),
                "--temperature", str(args.temperature), "--out", str(out)]
    old = sys.argv
    sys.argv = argv
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            mod.main()
    finally:
        sys.argv = old


# ------------------------------------------------------------------ API calls
def text_of(message):
    return "".join(b.text for b in message.content if getattr(b, "type", "") == "text")


def params(args, system, user, temperature):
    return {"model": args.model, "max_tokens": args.max_tokens, "temperature": temperature,
            "system": system, "messages": [{"role": "user", "content": user}]}


def fetch_mock(pending, env, args):
    m = _ORIGINAL_MOCKS["hotel" if env == "hotel" else "env"](args.seed)
    out = {}
    for k, (system, user, n, temp) in pending.items():
        g, s = m.generate(system, user, n, temp)
        out[k] = (g, s, "mock")
    return out, []


def fetch_direct(pending, args, log):
    import anthropic
    client = anthropic.Anthropic(max_retries=8)
    jobs = [(k, j, system, user, (0.0 if j < 0 else temp))
            for k, (system, user, n, temp) in pending.items() for j in range(-1, n)]

    def call(job):
        k, j, system, user, temp = job
        m = client.messages.create(**params(args, system, user, temp))
        return k, j, text_of(m), m.model, m.usage.input_tokens, m.usage.output_tokens

    res = {}
    tok_in = tok_out = 0
    with ThreadPoolExecutor(args.threads) as ex:
        for k, j, txt, model, ti, to in ex.map(call, jobs):
            res.setdefault(k, {})[j] = (txt, model); tok_in += ti; tok_out += to
    log.append({"mode": "direct", "requests": len(jobs), "input_tokens": tok_in, "output_tokens": tok_out})
    return assemble(pending, res), []


def fetch_batch(pending, args, log):
    import anthropic
    client = anthropic.Anthropic(max_retries=8)
    reqs = []
    for k, (system, user, n, temp) in pending.items():
        reqs.append({"custom_id": f"{k}-g", "params": params(args, system, user, 0.0)})
        reqs += [{"custom_id": f"{k}-s{j}", "params": params(args, system, user, temp)} for j in range(n)]
    res = {}
    for i in range(0, len(reqs), args.batch_size):
        chunk = reqs[i:i + args.batch_size]
        b = client.messages.batches.create(requests=chunk)
        print(f"  batch {b.id}: {len(chunk)} requests submitted", flush=True)
        while True:
            b = client.messages.batches.retrieve(b.id)
            if b.processing_status == "ended":
                break
            time.sleep(60)
        tok_in = tok_out = ok = 0
        for r in client.messages.batches.results(b.id):
            if r.result.type != "succeeded":
                continue
            k, tag = r.custom_id.rsplit("-", 1)
            j = -1 if tag == "g" else int(tag[1:])
            m = r.result.message
            res.setdefault(k, {})[j] = (text_of(m), m.model)
            tok_in += m.usage.input_tokens; tok_out += m.usage.output_tokens; ok += 1
        log.append({"mode": "batch", "batch_id": b.id, "requests": len(chunk), "succeeded": ok,
                    "input_tokens": tok_in, "output_tokens": tok_out})
        print(f"  batch {b.id}: {ok}/{len(chunk)} succeeded", flush=True)
    return assemble(pending, res), []


def assemble(pending, res):
    """Keep only prompts whose answer and all samples came back; the rest stay pending for the next round."""
    out = {}
    for k, (system, user, n, temp) in pending.items():
        got = res.get(k, {})
        if all(j in got for j in range(-1, n)):
            out[k] = (got[-1][0], [got[j][0] for j in range(n)], got[-1][1])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", choices=["hotel", "restaurant", "errands"], required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--tasks", type=int, required=True, help="150 for hotel and restaurant, 50 for errands")
    ap.add_argument("--out", required=True)
    ap.add_argument("--api", choices=["batch", "direct", "mock"], default="mock")
    ap.add_argument("--model", default="claude-haiku-5-5")
    ap.add_argument("--samples", type=int, default=10)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=300)
    ap.add_argument("--threads", type=int, default=4, help="parallel requests for --api direct")
    ap.add_argument("--batch-size", type=int, default=5000, help="requests per batch (keeps each under 256 MB)")
    ap.add_argument("--max-rounds", type=int, default=8)
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    cache = Cache(out / "api_cache.jsonl")
    log_path = out / "api_log.jsonl"
    work = out / "_round"
    for rnd in range(1, args.max_rounds + 1):
        pending = {}
        run_loop(args.env, args, work, CachedBackend(cache, pending))
        if not pending:
            break
        print(f"round {rnd}: {len(pending)} prompts to send ({len(pending) * (args.samples + 1)} requests)",
              flush=True)
        log = []
        if args.api == "mock":
            got, _ = fetch_mock(pending, args.env, args)
        elif args.api == "direct":
            got, _ = fetch_direct(pending, args, log)
        else:
            got, _ = fetch_batch(pending, args, log)
        for k, (g, s, model) in got.items():
            cache.add(k, g, s, model)
        with log_path.open("a") as f:
            for entry in log:
                f.write(json.dumps({"round": rnd, **entry}) + "\n")
        print(f"round {rnd}: {len(got)}/{len(pending)} prompts complete", flush=True)
    else:
        sys.exit("Stopped: prompts still pending after the maximum number of rounds; rerun to resume.")

    # final pass: every prompt is cached, so this writes the real outputs
    shutil.rmtree(work, ignore_errors=True)
    for f in ["rows.jsonl", "summary.txt", "rows.partial.jsonl"]:
        (out / f).unlink(missing_ok=True)
    run_loop(args.env, args, work, CachedBackend(cache, {}))
    for f in ["rows.jsonl", "summary.txt"]:
        shutil.move(str(work / f), str(out / f))
    shutil.rmtree(work, ignore_errors=True)

    rows = [json.loads(l) for l in open(out / "rows.jsonl") if l.strip()]
    assert not any(PENDING in (r["greedy_raw"] + "".join(r["samples_raw"])) for r in rows)
    entries = [json.loads(l) for l in open(log_path)] if log_path.exists() else []
    tin = sum(e.get("input_tokens", 0) for e in entries); tout = sum(e.get("output_tokens", 0) for e in entries)
    cost = sum((e.get("input_tokens", 0) * PRICES[e["mode"]][0] + e.get("output_tokens", 0) * PRICES[e["mode"]][1])
               / 1e6 for e in entries)
    models = sorted({r["model"] for r in cache.d.values()})
    meta = {"env": args.env, "seed": args.seed, "tasks": args.tasks, "model_requested": args.model,
            "model_versions_returned": models, "answer_temperature": 0.0, "sample_temperature": args.temperature,
            "samples": args.samples, "max_tokens": args.max_tokens, "rows": len(rows),
            "input_tokens": tin, "output_tokens": tout, "estimated_cost_usd": round(cost, 2)}
    (out / "api_meta.json").write_text(json.dumps(meta, indent=1))
    print((out / "summary.txt").read_text() if (out / "summary.txt").exists() else "")
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
