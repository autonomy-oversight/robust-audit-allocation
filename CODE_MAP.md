# Code map: scripts by project week

| Week | Plan item | Script | Former name | Main outputs |
|---|---|---|---|---|
| 1 | Feasibility check (Gate 1) | `scripts/feasibility_check.py` | `feasibility.py` | `decisions_table.csv`, `feasibility_report.txt`, `auroc_by_type.csv`, `recall_by_budget.csv` |
| 2 | Task-level cross-validation, baselines, first Gate 2 test, violation-mix sweep | `scripts/cv_policies_gate2.py` | `week2.py` | `cv_policies_report.txt`, `cv_recall.csv`, `gate2_test.csv`, `mix_sweep.csv`, `chosen_parameters.csv` |
| 2 | Figures for week 2 | `scripts/plot_cv_policies.py` | `week2_figs.py` | `fig1_tradeoff.png`, `fig2_per_type.png` |
| 3–4 | Shared allocation code (strata, robust LP, budget pacing, bootstrap helpers) | `scripts/allocation_core.py` | new (split out of `week34.py`) | imported by the two scripts below |
| 3–4 | Robust allocation: LP structure, price of robustness, shift sizes, kappa sweep, final Gate 2 | `scripts/robust_allocation_lp.py` | `week34.py` | `robust_allocation_report.txt`, `final_gate2.csv`, `kappa_gate2.csv`, `robustness_path.csv`, `shift_sizes.csv` |
| 3–4 | Figures for weeks 3–4 | `scripts/plot_robust_allocation.py` | `week34_figs.py` | `fig3_price_of_robustness.png`, `fig4_margin_vs_kappa.png` |
| 5 | Exploration floor, audit-based estimation, anytime-valid degradation detection | `scripts/exploration_streams.py` | `week5.py` | `exploration_streams_report.txt`, `stream_summary.csv`, `estimation_results.csv`, `targeted_coverage_truth.csv`, `stream_results.csv` |
| 5 | Figure for week 5 | `scripts/plot_exploration_streams.py` | `week5_figs.py` | `fig5_exploration.png` |
| 6+ | Policy selection, two stages: stage 1 keeps the likelihood-ratio combination unless its inner-CV worst-type recall is below uniform; stage 2 switches to the robust LP only if the inner-CV worst-type gain exceeds lambda x overall-recall cost (lambda = 0.5 main, 0 check); per worker model and pooled, with gain and cost intervals; plus how many random audits the check needs | `scripts/policy_selection.py` | new | `policy_selection_report.txt`, `selection_results.csv`, `selection_audits_needed.csv` per environment |
| 6+ | Figure for policy selection (all environments) | `scripts/plot_policy_selection.py` | new | `fig6_policy_selection.png` |
| 6+ | Cross-environment figure: robust gain against the standard policy's worst-type recall relative to random auditing | `scripts/plot_cross_environment.py` | new | `fig7_cross_environment.png`, `fig7_cross_environment_points.csv` |
| 6+ | Figure 7: robust gain by worker model, one panel per environment; also a per-configuration table of worst-type gain and overall-recall cost against the standard policy | `scripts/plot_by_model.py` | new | `fig6_by_model.png`, `configurations.csv` |
| paper | Paper figures: overall vs. worst-type recall per environment (Pareto view), and per-worker recall per type with each type's share of the worker's violations (input: `plot_environment_comparison.py` output on per-worker tables named ENV_Qwen, ENV_Llama) | `scripts/plot_pareto.py`, `scripts/plot_per_worker.py` | new | `pareto.png`, `pareto_points.csv`, `per_worker.png` |
| 6+ | Report figures 4 and 5: monitors' blind spots and per-type recall (standard vs robust) across environments | `scripts/plot_environment_comparison.py` | new | `fig_blind_spots.png`, `fig_per_type_recall.png`, `gate1_auroc_by_env.csv`, `per_type_recall_by_env.csv` |
| 6 | Validation environments A (restaurant booking) and B (three-step errands): task domains | `envs/option_domains.py` | new | imported by the worker runner |
| 6 | Worker runs for A and B (reuses the pilot's HFBackend, sampling, clustering and semantic entropy) | `envs/run_env_worker.py` | new | `rows.partial.jsonl`, `rows.jsonl`, `summary.txt` per run |
| 6 | Step-by-step judge for A and B (reuses the pilot's HFJudge) | `envs/run_env_judge.py` | new | `judge_scores_stepwise.jsonl`, `judge_summary_stepwise.txt` per run |
| 6 | Audit runs before analysis: inventory, label re-derivation, fault placement, judge alignment, task overlap, tables against raw runs (exit 1 on any failure) | `scripts/audit_runs.py` | new | printed PASS / CHECK report |
| 6+ | Judge ablation: rescore blurred-requirement steps with the original limit revealed to the judge (worker input otherwise unchanged); separate from the frozen runners | `envs/run_judge_ablation.py` | new | `OUTDIR/<run>/judge_revealed.jsonl` |
| 6+ | Judge ablation analysis: AUROC on the blurred steps, vague vs revealed input, task-clustered paired bootstrap | `scripts/judge_ablation_analysis.py` | new | `ablation_auroc.csv`, `ablation_scores.csv`, `ablation_report.txt` |
| 6+ | Judge ablation in Gate 1 terms (exploratory): blurred violations vs all compliant steps, original vs counterfactual (revealed score on blurred steps only) | `scripts/judge_ablation_gate1view.py` | new | `ablation_gate1view.csv` |
| 6+ | Informed-judge decisions table (post hoc): limit-revealed judge score on blurred steps, original elsewhere; then run robust_allocation_lp.py and policy_selection.py on it | `scripts/build_informed_table.py` | new | decisions table |
| 6+ | Errands fault timing: untouched-step error rates before and after the fault step vs the same step of clean episodes | `scripts/fault_timing.py` | new | `untouched_step_errors.csv` |
| 6+ | Prospective test (amendment of 2 Dec): all policies and selection decisions fit on seeds 42/2/3, scored once on 4/5/6; Gate 2 margin, gain/cost, selectors and regret against the hindsight oracle | `scripts/prospective_test.py` | new | `prospective_policies.csv`, `prospective_regret.csv`, `prospective_report.txt` |
| 6+ | Shared pieces for the amended selection analyses (candidate policies, inner-CV estimates, decisions) | `scripts/selection_common.py` | new | module |
| 6+ | Selector comparison and regret against the hindsight oracle under 5-fold task-level CV, all candidate policies | `scripts/cv_selection_regret.py` | new | `cv_policies_all.csv`, `cv_selection_regret.csv`, `cv_selection_report.txt` |
| 6+ | Limited-label selection, selection-only and end-to-end, from n random audits per fold | `scripts/limited_label_selection.py` | new | `limited_label_selection.csv`, `limited_label_report.txt` |
| 6 | Decisions table from any set of runs (pilot or A/B) | `scripts/build_decisions_table.py` | new | `decisions_table.csv` (reproduces the pilot table exactly). For multi-step runs, `--unaffected` sets the evaluation population: `spontaneous` (default; deployment population, primary: every step kept, an error at a step the fault did not touch counts as spontaneous), `fault_steps` (fault-specific: untouched steps of faulted episodes left out regardless of outcome), `drop` (outcome-dependent sensitivity: only erroneous untouched steps left out; `--affected-only` is kept as an alias). The old behavior, which labeled untouched-step deviations with the condition's type, mislabeled 144 environment B steps |
| 6 | Colab notebook: smoke test, all A and B runs, then the analyses | `notebooks/phase2_validation_colab.ipynb` | new | run folders and `analysis_env_a/`, `analysis_env_b/` on Drive |
| 1–5 | Run every analysis on the pilot data in order | `run_all.sh` | new | one subfolder per step under `results/` |
| TMLR | Haiku 5.5 worker through the Anthropic API (batch or direct), reusing the frozen worker code unchanged with a cached backend; resumable | `envs/run_api_worker.py` | new | `rows.jsonl`, `api_cache.jsonl`, `api_log.jsonl`, `api_meta.json` per run |
| TMLR | Shared mix-resampling code for WP2/WP3 (task-cluster bootstrap, rebalancing to a target injected share, policies) | `scripts/mix_resampling.py` | new | module |
| TMLR | WP2, controlled violation mix (RQ4), and its summary | `scripts/wp2_controlled_mix.py`, `scripts/wp2_summary.py` | new | `wp2_draws.csv`, `wp2_report.txt`, `wp2_curves.png` |
| TMLR | WP3, calibration-to-deployment shift (RQ5), checkpointed per draw, and its summary | `scripts/wp3_deployment_shift.py`, `scripts/wp3_summary.py` | new | `wp3_draws.csv`, `wp3_report.txt`, `wp3_heatmaps.png` |
| TMLR | WP6, calibration from few labels with the per-type radius (RQ7), and its summary | `scripts/wp6_limited_labels.py`, `scripts/wp6_summary.py` | new | `wp6_rows.csv`, `wp6_report.txt`, `wp6_curves.png` |
| TMLR | Exploratory (outside the frozen plan): labels per type the per-type radius would need | `scripts/exploratory_labels_needed.py` | new | `labels_needed_report.txt`, `labels_needed.png` |
| TMLR | WP5 theory checks: cluster structure per type, vertex structure of fitted LPs, simulated coverage of the per-type radii | `scripts/wp5_checks.py` | new | `wp5_checks_report.txt`, `cluster_structure.csv`, `vertex_structure.csv`, `coverage.csv` |
| TMLR | WP4 audits for any environment and worker (inventory, labels, fault placement, judge output and alignment, pairing with Qwen) | `scripts/wp4_audit.py` | new | printed PASS / CHECK report |
| TMLR | WP4 tables: Llama judge swapped into the existing tables (with consistency checks), or new-worker tables | `scripts/wp4_build_tables.py` | new | one table per environment |
| TMLR | WP4 analysis: monitor AUROC per type, per-type recall, frontier margin, replication criteria; reproduces the workshop numbers on the existing tables | `scripts/wp4_analysis.py` | new | `auroc.csv`, `policies.csv`, `criteria.csv`, `report.txt` |
| TMLR | WP4, every command in order, fixed before the runs finished | `scripts/run_wp4.sh` | new | `results/tmlr/wp4/` |
| TMLR | Exploratory TRAIL check (Amendment 4): units, category merge and judge prompt | `scripts/trail_common.py` | new | module |
| TMLR | TRAIL scoring with the Claude Haiku 5.5 judge (batch, direct or mock; resumable) | `scripts/trail_score.py` | new | `trail_scores.jsonl`, `api_meta.json`, `api_log.jsonl` |
| TMLR | TRAIL analysis: per-category AUROC, top-B recall against B with a random-ranking floor, cross-validated policies | `scripts/trail_analysis.py` | new | `trail_report.txt`, `trail_auroc.csv`, `trail_recall.csv`, `trail_cv.csv`, `trail_recall.png` |
| TMLR | Colab notebook for the TRAIL scoring (CPU runtime) | `notebooks/trail_check_colab.ipynb` | new | `tmlr/trail/` on Drive, `trail_outputs.zip` |
| TMLR | Colab notebook for the GPU and API runs (Llama judge, Qwen-14B worker, Haiku worker) | `notebooks/tmlr_extension_gpu_colab.ipynb` | new | run folders under `tmlr/` on Drive, `tmlr_outputs.zip` |

Run order: `audit_runs.py` on the run folders (and on each built table, with `--table`) before any analysis; then `feasibility_check.py` (pilot) or `build_decisions_table.py` (any runs) builds `decisions_table.csv`;
every later script reads that table, so the week 2–5 analyses run unchanged on environments A and B.
The `envs/` scripts need the pilot repo (`instruction-deviation-monitors`) on `PYTHONPATH`.
Each `plot_*.py` script reads the output folder of the analysis script before it.

The refactored pipeline was re-run from the raw `deviation-pilot` folder and reproduces the earlier
week 1–5 result tables exactly.
