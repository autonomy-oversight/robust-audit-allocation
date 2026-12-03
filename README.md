# Robust audit allocation

Code for diagnosing and mitigating **audit starvation** in the oversight of LLM agents: budget-constrained auditing
that ranks actions by monitor suspicion can catch some kinds of violation less often than random auditing would.

Cheap monitors (here, semantic entropy and an LLM judge) score each agent action, and a small budget of trusted
audits goes to the most suspicious ones. When the monitors have complementary blind spots, the ranking that
maximizes overall recall can leave one violation type almost unaudited. This repository contains:

- three agentic environments (hotel booking, restaurant booking, three-step errands) with four violation types:
  spontaneous errors, buried requirements, vague requirements and injected notes;
- the decision tables, audit checks and monitor analyses;
- the allocation policies: likelihood-ratio ranking, ranking/uniform mixtures, a robust linear program over
  monitor-score strata, a type-balanced ranking and calibration-based selection rules;
- the evaluation: task-clustered cross-validation, a strict mixture-frontier comparator, a judge information
  ablation, limited-label calibration, exploration and estimation streams, and a prospective test on new seeds.

## Requirements

```bash
pip install -r requirements.txt
```

The analyses run on a laptop CPU. Generating new runs (`envs/`) needs a GPU (a Colab T4 is enough) and the worker,
sampling, semantic-entropy and judge code of the pilot repository
[`instruction-deviation-monitors`](https://github.com/autonomy-oversight/instruction-deviation-monitors) on
`PYTHONPATH`. Use its tag `v1.0`, the version used for the paper.

## Generating runs

`notebooks/phase2_validation_colab.ipynb` runs the smoke test, every worker and judge cell for the restaurant and
errands environments, and the analyses, writing to Google Drive and resuming after interruptions. Without a GPU,
a dry run checks the pipeline (numbers meaningless):

```bash
export PYTHONPATH=path/to/instruction-deviation-monitors
python envs/run_env_worker.py --env errands --backend mock --tasks 5 --out /tmp/test
python envs/run_env_judge.py /tmp/test --backend mock
```

## Running the analyses

```bash
bash run_all.sh path/to/deviation-pilot results          # hotel pilot, every analysis in order
```

For the restaurant and errands runs, `scripts/build_decisions_table.py` builds the table every analysis reads
(see `run_all.sh` for the errands populations), and `scripts/audit_runs.py` checks runs and tables before any
analysis. `CODE_MAP.md` describes every script, its inputs and outputs.

The raw runs are not included in this repository.

## Where each result in the paper comes from

| Result | Scripts |
|---|---|
| Monitor AUROC per violation type (Figure 1), per-type recall (Figure 2) | `plot_environment_comparison.py` |
| Per-worker recall (Figure 3) | `plot_environment_comparison.py` on per-worker tables, then `plot_per_worker.py` |
| Overall vs. worst-type recall (Figure 4) | `robust_allocation_lp.py` (robustness path), then `plot_pareto.py` |
| Gain against starvation (Figure 5) | `plot_cross_environment.py` |
| Judge information ablation, informed judge (Table 1) | `envs/run_judge_ablation.py` (GPU), `judge_ablation_analysis.py`, `judge_ablation_gate1view.py`, `build_informed_table.py` |
| Robust policy against the mixture frontier, transfer between workers (Table 2) | `robust_allocation_lp.py` |
| Limited-label calibration (Table 3) | `limited_label_selection.py` |
| Selection rules and regret | `cv_selection_regret.py`, `prospective_test.py` |
| Exploration and estimation bias | `exploration_streams.py` |
| Fault timing check | `fault_timing.py` |

All scripts are in `scripts/` unless a path is given.

## License

This project is released under the [MIT License](LICENSE).
