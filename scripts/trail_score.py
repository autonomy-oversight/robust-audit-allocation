"""Exploratory TRAIL check (PREREGISTRATION.md, Amendment 4): score every model-call span of TRAIL with the
Claude Haiku 5.5 judge through the Anthropic API. Resumable: every response is cached in OUT/api_cache.jsonl, and a
rerun sends only what is missing.

Usage:
  python trail_score.py TRAIL_BENCHMARKING_DIR OUT [--api batch|direct|mock] [--model claude-haiku-5-5] [--limit N]
Writes OUT/trail_scores.jsonl (trace_id, span_id, split, score, parsed, text, model), OUT/api_meta.json
(model versions returned, tokens, estimated cost) and OUT/api_log.jsonl (batch ids and states).
Needs ANTHROPIC_API_KEY for batch and direct; mock writes random scores, for tests only.
"""
import argparse
import json
import os
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trail_common as tc

PRICE = {"batch": (0.05, 0.25), "direct": (0.10, 0.50), "mock": (0.0, 0.0)}   # USD per million tokens, Haiku 5.5


def parse(text):
    m = re.findall(r"Score:\s*(\d{1,3})", text or "")
    return (min(100, int(m[-1])), True) if m else (None, False)


def params(model, prompt):
    return dict(model=model, max_tokens=400, temperature=0.0, system=tc.JUDGE_SYSTEM,
                messages=[{"role": "user", "content": prompt}])


class Cache:
    def __init__(self, path):
        self.path, self.d = path, {}
        if os.path.exists(path):
            for line in open(path):
                if line.strip():
                    r = json.loads(line); self.d[r["key"]] = r

    def add(self, r):
        self.d[r["key"]] = r
        with open(self.path, "a") as f:
            f.write(json.dumps(r) + "\n")


def run_batch(client, todo, model, log):
    for i in range(0, len(todo), 5000):
        chunk = todo[i:i + 5000]
        b = client.messages.batches.create(requests=[{"custom_id": k, "params": params(model, p)} for k, p in chunk])
        log(dict(batch=b.id, n=len(chunk), state="created"))
        while True:
            b = client.messages.batches.retrieve(b.id)
            if b.processing_status == "ended":
                break
            time.sleep(60)
        log(dict(batch=b.id, state="ended", counts=json.loads(b.request_counts.model_dump_json())))
        for e in client.messages.batches.results(b.id):
            if e.result.type == "succeeded":
                m = e.result.message
                yield e.custom_id, "".join(c.text for c in m.content if c.type == "text"), m.model, \
                    m.usage.input_tokens, m.usage.output_tokens
            else:
                log(dict(batch=b.id, custom_id=e.custom_id, result=e.result.type))


def run_direct(client, todo, model, log):
    def one(kp):
        k, p = kp
        m = client.messages.create(**params(model, p))
        return k, "".join(c.text for c in m.content if c.type == "text"), m.model, m.usage.input_tokens, m.usage.output_tokens
    with ThreadPoolExecutor(4) as ex:
        yield from ex.map(one, todo)


def run_mock(todo, model, log):
    rng = random.Random(0)
    for k, p in todo:
        yield k, f"- mock check\nScore: {rng.randint(0, 100)}", model + "-mock", len(p) // 4, 30


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trail"); ap.add_argument("out")
    ap.add_argument("--api", choices=["batch", "direct", "mock"], default="batch")
    ap.add_argument("--model", default="claude-haiku-5-5")
    ap.add_argument("--limit", type=int, default=0, help="score only the first N spans (pilot)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    units, _ = tc.load_units(a.trail)
    if a.limit:
        units = units[:a.limit]
    prompts = {f"{u['trace_id']}-{u['span_id']}": tc.judge_prompt(u["span"]) for u in units}
    cache = Cache(os.path.join(a.out, "api_cache.jsonl"))
    logf = open(os.path.join(a.out, "api_log.jsonl"), "a")
    log = lambda r: (logf.write(json.dumps({"time": time.time(), **r}) + "\n"), logf.flush(), print(r, flush=True))
    client = None
    if a.api != "mock":
        import anthropic
        client = anthropic.Anthropic(max_retries=8)
    for attempt in (1, 2):   # second round retries spans whose score could not be parsed
        todo = [(k, p) for k, p in prompts.items() if k not in cache.d or (attempt == 2 and not cache.d[k]["parsed"]
                                                                             and cache.d[k].get("attempt", 1) == 1)]
        if not todo:
            continue
        print(f"round {attempt}: {len(todo)} spans to score", flush=True)
        gen = run_mock(todo, a.model, log) if a.api == "mock" else \
            (run_batch if a.api == "batch" else run_direct)(client, todo, a.model, log)
        for k, text, model, tin, tout in gen:
            s, ok = parse(text)
            cache.add(dict(key=k, text=text, score=s, parsed=ok, model=model, tin=tin, tout=tout, attempt=attempt))
    rows, tin, tout, models = [], 0, 0, set()
    for u in units:
        k = f"{u['trace_id']}-{u['span_id']}"
        r = cache.d.get(k)
        if r is None:
            continue
        tin += r["tin"]; tout += r["tout"]; models.add(r["model"])
        rows.append(dict(trace_id=u["trace_id"], span_id=u["span_id"], split=u["split"], score=r["score"],
                         parsed=r["parsed"], model=r["model"], text=r["text"]))
    with open(os.path.join(a.out, "trail_scores.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    pin, pout = PRICE[a.api]
    meta = dict(api=a.api, model_requested=a.model, model_versions_returned=sorted(models), spans=len(units),
                scored=sum(r["parsed"] for r in rows), unparsed=sum(not r["parsed"] for r in rows),
                input_tokens=tin, output_tokens=tout, estimated_cost_usd=round(tin / 1e6 * pin + tout / 1e6 * pout, 2))
    json.dump(meta, open(os.path.join(a.out, "api_meta.json"), "w"), indent=1)
    print(meta)


if __name__ == "__main__":
    main()
