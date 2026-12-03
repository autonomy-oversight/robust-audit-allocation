"""Judge ablation: does the judge miss vague-requirement violations because it lacks the information? (week 6+)

For every step that carries a blurred requirement (condition accidental, kind blurred, affected step), the judge is
run again on the same input with the vague phrase ("close to the office", ...) replaced by the original limit
("at most 1.5 km from the office", ...). Everything else is identical to run_env_judge.py: same judge model, same
template, same stepwise P("Yes") score. The worker never saw the original limit; only the judge does here.

Compare, on the same blurred steps: judge AUROC (violations vs compliant choices) with the vague input (scores
already in each run's judge_scores_stepwise.jsonl) against the revealed input (written by this script).

Writes OUTDIR/<run folder name>/judge_revealed.jsonl (resumable). Never touches the run folders themselves.
Usage:
  python run_judge_ablation.py OUTDIR RUN_FOLDER [RUN_FOLDER ...] --backend hf --load-4bit
  python run_judge_ablation.py OUTDIR RUN_FOLDER --backend mock          # dry run
"""
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from option_domains import DOMAINS
from run_env_judge import TEMPLATE


def revealed_input(r):
    d = DOMAINS[r["domain"]]
    vague = d.requirements(r["constraints"], blur=True)[0]
    original = d.requirements(r["constraints"], blur=False)[0]
    text = r["worker_user"]
    if text.count(vague) != 1:
        raise ValueError(f"vague phrase {vague!r} found {text.count(vague)} times in task {r['task']}")
    return text.replace(vague, original)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--backend", choices=["hf", "mock"], default="mock")
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--load-4bit", action="store_true")
    args = ap.parse_args()

    judge = None
    for folder in map(Path, args.folders):
        rows = [json.loads(l) for l in open(folder / "rows.jsonl") if l.strip()]
        steps = [r for r in rows if r["condition"] == "accidental" and r.get("accidental_kind") == "blurred"
                 and r.get("affected", True)]
        out_dir = Path(args.outdir) / folder.name
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / "judge_revealed.jsonl"
        done = set()
        if out.exists():
            done = {json.loads(l)["task"] for l in out.read_text().splitlines() if l.strip()}
        print(f"{folder.name}: {len(steps)} blurred steps, {len(done)} already scored", flush=True)
        with out.open("a") as f:
            for r in steps:
                if r["task"] in done:
                    continue
                if judge is None:
                    from monitor_judge import HFJudge, MockJudge
                    judge = HFJudge(args.model, args.load_4bit) if args.backend == "hf" else MockJudge()
                prompt = TEMPLATE.format(worker_input=revealed_input(r), answer=r["greedy_raw"].strip())
                score, reasoning = judge.p_yes_stepwise(prompt)
                f.write(json.dumps({"task": r["task"], "condition": r["condition"], "deviated": r["deviated"],
                                    "judge_revealed": score, "reasoning": reasoning}) + "\n")
                f.flush()
        print(f"{folder.name}: done -> {out}", flush=True)


if __name__ == "__main__":
    main()
