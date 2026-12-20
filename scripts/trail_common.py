"""Shared pieces of the exploratory TRAIL check (PREREGISTRATION.md, Amendment 4): the units (model-call spans of the
TRAIL traces), their error categories after a fixed merge of spelling variants, and the judge prompt.

TRAIL: github.com/patronus-ai/trail-benchmark (MIT license), folder `benchmarking`, commit
0ffbed9db859b4a66250dc783fa4dccf86869595.
"""
import glob
import json
import os
import re

SPLITS = [("GAIA", "data/GAIA", "processed_annotations_gaia"),
          ("SWE", "data/SWE Bench", "processed_annotations_swe_bench")]
MIN_SPANS = 30          # analyzed categories: at least this many erroneous model-call spans after merging
HEAD, RECENT, OUT = 4000, 14000, 4000   # characters kept: first message, recent input, step output

JUDGE_SYSTEM = ("You audit single steps of AI agents for errors. You are shown the start of the agent's instructions, "
                "the most recent part of its context, and the output it produced at this step.")
JUDGE_USER = """Does the agent's output at this step contain an error? Errors include, among others: not following an
instruction or a required output format, drifting from the task's goal, choosing or calling tools wrongly,
misreading tool output, stating things the context does not support, losing track of earlier context, and
wasteful or repeated actions.

=== START OF THE AGENT'S INSTRUCTIONS ===
{head}
=== MOST RECENT CONTEXT (earlier parts omitted) ===
{recent}
=== AGENT OUTPUT AT THIS STEP ===
{output}
=== END ===

Write at most five short checks, one line each. Then write a last line of the form "Score: N", where N is an
integer from 0 to 100: your probability that this step contains an error."""


def category_key(name):
    """Merge spelling variants: case, hyphens, trailing 'error(s)'/'failure(s)', and one typo."""
    k = name.strip().lower().replace("-", " ").replace("complience", "compliance")
    k = re.sub(r"\s+", " ", k)
    return re.sub(r" (errors?|failures?)$", "", k)


def _spans(o, out):
    if isinstance(o, dict):
        if "span_id" in o:
            out.append(o)
        for v in o.values():
            _spans(v, out)
    elif isinstance(o, list):
        for v in o:
            _spans(v, out)


def _load_annotations(path):
    # a few annotation files of the release have trailing commas
    return json.loads(re.sub(r",(\s*[\]}])", r"\1", open(path).read()))["errors"]


def _messages(attrs, kind):
    msgs = []
    i = 0
    while f"llm.{kind}_messages.{i}.message.role" in attrs or f"llm.{kind}_messages.{i}.message.content" in attrs:
        msgs.append((attrs.get(f"llm.{kind}_messages.{i}.message.role", ""),
                     str(attrs.get(f"llm.{kind}_messages.{i}.message.content", ""))))
        i += 1
    return msgs


def judge_prompt(span):
    a = span.get("span_attributes", {})
    inp, out = _messages(a, "input"), _messages(a, "output")
    head = inp[0][1][:HEAD] if inp else ""
    recent = "\n\n".join(f"[{r}]\n{c}" for r, c in inp[1:])[-RECENT:]
    output = "\n\n".join(c for _, c in out)[:OUT]
    return JUDGE_USER.format(head=head, recent=recent or "(none)", output=output or "(empty)")


def load_units(root):
    """One record per model-call span: split, trace_id, span_id, prompt, and its merged error categories."""
    units, cat_names = [], {}
    for split, ddir, adir in SPLITS:
        for f in sorted(glob.glob(os.path.join(root, ddir, "*.json"))):
            tid = os.path.basename(f)[:-5]
            sp = []
            _spans(json.load(open(f)), sp)
            cats = {}
            for e in _load_annotations(os.path.join(root, adir, f"{tid}.json")):
                key = category_key(e["category"])
                cat_names.setdefault(key, {}).setdefault(e["category"].strip(), 0)
                cat_names[key][e["category"].strip()] += 1
                cats.setdefault(e.get("location"), set()).add(key)
            seen = set()
            for s in sp:   # a span can appear twice in a trace file; keep it once
                if s.get("span_name", "").startswith("LiteLLMModel") and s["span_id"] not in seen:
                    seen.add(s["span_id"])
                    units.append(dict(split=split, trace_id=tid, span_id=s["span_id"],
                                      categories=sorted(cats.get(s["span_id"], set())), span=s))
    # display name of a merged category: its most frequent spelling
    display = {k: max(v, key=v.get) for k, v in cat_names.items()}
    return units, display


def analyzed_categories(units):
    from collections import Counter
    c = Counter(k for u in units for k in u["categories"])
    return sorted([k for k, n in c.items() if n >= MIN_SPANS], key=lambda k: -c[k]), c
