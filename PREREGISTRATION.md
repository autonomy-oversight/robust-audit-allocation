# Frozen analysis plan: TMLR extension

**Version:** 1 (draft for sign-off) · **Date:** 2026-12-16
**Covers:** the new experiments of the journal version (work packages WP2 to WP6).
**Freeze rule:** this file is committed and the repository tagged `prereg-v1` before any new run or new analysis.
The only exception is the Haiku pilot (Section 6.3), whose outputs check token counts and parsing and are then
discarded. Any later change is a dated amendment at the end of this file, written before the affected analysis runs.

## 1. Status of each analysis

Every result in the paper carries one of three labels:

- **Original:** reported in the workshop paper, from the existing 10,800 decisions. Not re-tested here.
- **Confirmatory:** specified in this file before its data or analysis existed.
- **Exploratory:** decided after seeing results. Reported as such, never as confirmatory.

## 2. Research questions

| RQ | Question | Work package |
| --- | --- | --- |
| RQ4 | How sensitive is worst-type recall to the violation mix, holding each type's score distribution fixed? | WP2 |
| RQ5 | Under calibration-to-deployment shift in the violation mix, how much worst-type recall does robust allocation preserve against nominal optimization and an oracle, at what cost in overall recall and budget compliance? | WP3 |
| RQ6 | Do the blind spots and the starvation persist with a judge from another model family, a larger worker and a proprietary worker from a third family? | WP4 |
| RQ7 | How many calibration labels does robust allocation need, and can a finite-sample bound set the robustness radius per type? | WP5, WP6 |

RQ1 to RQ3 are answered in the workshop paper and are not re-tested.

## 3. Data

- **Existing decisions:** hotel and restaurant (seeds 42, 2, 3; 2,700 decisions each), errands (seeds 42, 2, 3, 4, 5, 6;
  5,400 decisions); workers Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct; monitors semantic entropy and the Qwen judge.
  Tables as built by `scripts/build_decisions_table.py`; errands uses the deployment population (all steps kept).
- **Violation types:** spontaneous, buried, vague requirement (`blurred` in the data), injected note.
- **New decisions (WP4):** Section 6.
- **Folds:** the existing 5-fold task-level split, both workers' copies of a task in the same fold. New configurations
  reuse the same task-to-fold assignment.

## 4. Common definitions

- **Budgets:** 5%, 10% and 20% of decisions.
- **Strata:** 15 (3 entropy bins by 5 judge bins), boundaries at training-fold quantiles.
- **Policies:**
  - *Uniform:* every decision audited with probability B.
  - *Standard:* logistic regression on both scores and their interaction; audit the top B fraction.
  - *Tuned mixture:* standard ranking mixed with uniform, mixing weight tuned on training folds for worst-type recall.
  - *Nominal LP:* ρ = 0, fit on the calibration mix.
  - *Robust LP:* ρ = 1, κ in {0, 0.02, 0.05, 0.1} by nested 3-fold cross-validation on training tasks.
  - *Oracle LP:* the robust LP fit on training folds rebalanced to the deployment mix (reference only, WP3).
- **Budget on held-out data:** ranking policies audit the top B fraction of each held-out fold; LP policies are rescaled
  by a common factor (capped at 1) to a mean audit probability of B. Both use scores only, never labels.
- **Metrics:**
  - *Worst-type recall:* the minimum over types of the share of that type's violations audited.
  - *Overall recall:* the share of all violations audited.
  - *Recall disparity:* best-type recall minus worst-type recall.
  - *Audit share per type:* the fraction of audited violations that belong to each type.
  - *Regret against the oracle:* oracle worst-type recall minus the policy's.
  - *Realized audit rate before rescaling,* and *budget violation* = |realized rate − B| / B.
  - *Frontier margin* (the workshop paper's "Gate 2 margin"): robust worst-type recall minus the best worst-type recall
    among ranking/uniform mixtures (three rankings, 201 mixing weights) with at least the robust policy's overall recall.

## 5. Mix resampling (shared by WP2 and WP3)

For a worker w, environment e and target injected-note share s:

1. Draw tasks with replacement within each fold (task-cluster bootstrap), keeping every decision of a drawn task.
2. Keep all compliant decisions of the drawn tasks.
3. Let V be the number of violations among the drawn tasks. Set the injected-note count to round(s · V) and split the
   remaining (1 − s) · V among the other three types in their observed proportions for (w, e).
4. Draw each type's target count from that type's violations among the drawn tasks, without replacement up to the
   available count and with replacement beyond it. The number of draws with replacement is recorded per cell.

This keeps total violations, total decisions and each type's score distribution fixed and changes only the mix.
Calibration and evaluation always use disjoint task folds, so a duplicated violation never appears on both sides.

**Limit, stated in the paper:** resampling tests sensitivity given the workers' existing behavior and scores. It does not
show how a worker would behave at a different violation frequency.

## 6. Work packages

### 6.1 WP2: Controlled violation mix (RQ4), confirmatory

- **Grid:** s = 0.1, 0.2, …, 0.9; per worker and environment; budgets 5%, 10%, 20%; 100 draws per cell.
- **Procedure:** the same target share s in calibration and evaluation folds; 5-fold cross-validation within each draw.
- **Policies:** uniform, standard, tuned mixture, robust LP.
- **Outcomes:** worst-type recall, overall recall, recall disparity and audit share per type, as curves over s.
- **Primary contrast:** worst-type recall of the standard policy at s = 0.8 minus at s = 0.2, at a 10% budget,
  per worker and environment (6 contrasts), with 95% percentile intervals over the 100 draws, Holm-corrected across
  the 6. The same contrast for the robust LP is reported beside it.
- **Shape:** no monotonic trend is assumed. Curves are reported in full, with the share at which the standard policy's
  worst-type recall first falls below B, if any.

### 6.2 WP3: Calibration-to-deployment shift (RQ5), confirmatory

- **Grid:** calibration share c in {0.2, 0.35, 0.5, 0.65, 0.8} by deployment share d in {0.1, 0.2, …, 0.9}: 45 pairs per
  worker, environment and budget; 50 draws per cell.
- **Procedure:** training folds rebalanced to c, held-out fold rebalanced to d, within each draw and fold. The oracle LP
  is fit on training folds rebalanced to d.
- **Policies:** uniform, standard, tuned mixture, nominal LP, robust LP, oracle LP.
- **Primary metric:** mean worst-type regret against the oracle over the 42 pairs where c differs from d, at a 10% budget,
  per worker and environment.
- **Primary comparisons:** robust LP against nominal LP, and robust LP against standard, on that metric (12 comparisons,
  Holm-corrected), with 95% percentile intervals over draws. The cost is reported beside each: the mean loss in overall
  recall against the standard policy over the same 42 pairs.
- **Secondary:** all budgets; the full calibration-by-deployment heatmap of worst-type recall (standard and robust
  panels); realized audit rate before rescaling and budget violation; frontier margin per cell.
- **Exploratory, score-distribution shift:** policies calibrated on one worker and deployed on another, including
  calibration on the open workers and deployment on Haiku 5.5 (Section 6.3).

### 6.3 WP4: Model diversity (RQ6), confirmatory

New configurations, each generated with the existing environment code and seeds:

| Configuration | Worker | Judge | Environments | Estimated cost |
| --- | --- | --- | --- | --- |
| Cross-family judge | existing Qwen and Llama decisions | Llama-3.1-8B-Instruct, 4-bit | all three | 10–15 T4 hours |
| Larger worker | Qwen2.5-14B-Instruct, 4-bit | existing Qwen judge | restaurant (seeds 42, 2, 3) | 15–20 T4 hours |
| Proprietary worker | Claude Haiku 5.5 (`claude-haiku-5-5`) | existing Qwen judge | all three, same seeds | about $8 in batch API fees, plus 5–8 T4 hours for the judge |
| Optional | Qwen2.5-14B with the Llama judge; Opus 5.5 worker on restaurant | | | only if budget allows; exploratory |

- **Generation settings:**
  - *Open workers:* greedy answer plus 10 samples at temperature 1.0, no top-p or top-k, as in the existing runs.
  - *Haiku 5.5:* temperature 0 for the answer (the closest available setting to greedy decoding; not guaranteed to be
    deterministic), 10 samples at temperature 1.0, `max_tokens` 300, extended thinking off, identical system prompt and
    instructions, submitted through the Message Batches API. The exact model version string is recorded.
  - *Llama judge:* the existing judge prompt unchanged; score = probability of "Yes" at the verdict.
- **Parsing:** answers are mapped to options by the existing `to_cluster` rule; unparsed answers count as their own
  cluster, as before.
- **Haiku pilot:** 50 decisions from restaurant seed 42 at standard API prices, to check token counts and parsing.
  Its outputs are discarded; the batch run regenerates those decisions.
- **Audits before analysis:** label consistency, fault placement and judge alignment, as for the existing runs.
- **Analyses per configuration:** the workshop pipeline (monitor AUROC per type, per-type recall, frontier margin) plus
  WP2 and WP3 where the configuration has its own worker decisions.
- **Replication criteria, fixed in advance:**
  - *Blind spot replicates* if the judge-minus-entropy AUROC difference on vague-requirement violations has a 95% interval
    below zero on the held-out split.
  - *Starvation replicates* if the standard policy's worst-type recall is below B at two or more of the three budgets.
  - Each configuration is reported against both criteria, whichever way they come out.

### 6.4 WP5 and WP6: Calibration from few labels (RQ7)

- **Per-type radius (to be proven in WP5, task T5.3):** for type t with n_t calibration labels over K = 15 strata,
  κ_t = sqrt((K · ln 2 + ln(|T| / δ)) / (2 n_t)), with δ = 0.05. This rests on a concentration bound for the
  total-variation distance between a type's estimated and true stratum distribution, with a union bound over types.
  The LP then maximizes z subject to z ≤ Σ_k F̂_tk π_k − κ_t (u − l) for every type t; the optimal z is the certified
  lower bound on worst-type recall. If the proof does not hold as stated, this rule is still evaluated, and the paper
  describes it as a heuristic.
- **Label grid:** 5%, 10%, 25%, 50% and 100% of training labels, drawn uniformly without replacement; 20 draws per fold;
  strata and κ fit only on the drawn labels.
- **Policies:** standard, robust LP with κ by cross-validation, robust LP with the per-type radius κ_t.
- **Primary outcomes, at a 10% budget:**
  - *Coverage:* the share of draws in which realized worst-type recall on held-out folds is at least the certified bound.
    If the theory holds, coverage should be at least 95%.
  - *Worst-type recall* of the κ_t rule against κ by cross-validation, with 95% percentile intervals over draws.
- **Secondary:** all budgets, realized audit rate, the size of κ_t per type at each label level.

## 7. Inference and multiplicity

- Single comparisons on fixed data: two-sided 95% intervals from a task-clustered paired bootstrap, 2,000 resamples,
  as in the workshop paper.
- Resampling experiments (WP2, WP3, WP6): 95% percentile intervals over draws, each draw including task-cluster
  resampling.
- Primary families are Holm-corrected as stated above; all other results are descriptive and labeled as such.

## 8. How null and negative results will be read

- **RQ4:** flat curves mean starvation is not sensitive to the mix within the observed behavior; the violation-mix
  mechanism is then reported as not supported.
- **RQ5:** robust no better than nominal means robustness adds nothing beyond optimization under mix shift; robust no
  better than standard, or better only at a large cost in overall recall, is reported as the condition under which
  robust allocation does not pay.
- **RQ6:** a blind spot or starvation that fails to replicate in a configuration is reported as configuration-specific,
  and the paper's general claims are narrowed accordingly.
- **RQ7:** a bound too loose to be useful at realistic label counts is reported as a result about label requirements,
  not hidden.

None of these outcomes is grounds for dropping an analysis from the paper.

## 9. Amendments

**Amendment 1 (2026-12-16, before any new run).** Section 6.3 described the open workers' sampling as "no top-p or
top-k, as in the existing runs". That does not match the existing runs, which used: Qwen models with the model's own
default cutoffs (its `generation_config`), Llama with top-p 1.0 and top-k 0 (`--top-p 1.0 --top-k 0`). New open-worker
runs use exactly these settings: Qwen2.5-14B-Instruct with its own defaults, like Qwen2.5-7B. The greedy answer is
limited to 20 new tokens, as in the existing runs. Haiku 5.5 is sampled with the API's default top-p and top-k.

**Amendment 2 (2026-12-17, before any WP2, WP3 or WP6 result was computed).** With 100 or 50 draws, percentile
p-values cannot fall below about 0.02 or 0.04, so a Holm correction over 6 or 12 comparisons could never be met.
The primary tests therefore use the draws' standard deviation with a normal approximation: z = estimate / SD over
draws, two-sided p-value, Holm across the family as planned. Percentile intervals stay as the reported intervals.
To make the WP2 and WP3 contrasts paired, each draw resamples tasks once and then rebalances the mix for every share
from that same set of tasks, each share with its own random stream. Rebalancing is done within each fold, so every
calibration and evaluation fold carries the target mix.
This amendment was written before the WP2 run started and pushed to the public repository after that run had
finished; it is committed on its own, before any WP2 or WP3 result file, so the commit history shows that order.

**Amendment 3 (2026-12-17, before any WP6 result was computed).** Details of WP6 that Section 6.4 leaves open:
- *Cells and draws:* each (environment, worker) is analysed separately, as in WP2 and WP3. A draw is a label subsample:
  in each of the 5 outer folds, the given fraction of training decisions is drawn uniformly without replacement, 20
  times; no task bootstrap is added (the label draw is the resampling meant in Section 7 for WP6). Draw j of every fold
  forms one cross-validated estimate, so worst-type recall comparisons use 20 paired draws per cell and label level.
- *Radius:* n_t is the number of drawn decisions of type t. Since total variation never exceeds 1, κ_t is capped at 1;
  a type with no drawn label gets κ_t = 1 (any estimated distribution is then valid).
- *Coverage* is assessed per (fold, draw), 100 events per cell and label level: realized worst-type recall on that
  held-out fold, over the types present in it, against the LP's optimal z (as stated in Section 6.4). Ties count as
  covered (tolerance 1e-9). A secondary version uses min(1, c) · z, where c is the factor that rescales the allocation
  to the budget on the held-out fold; this is the bound the theory gives after rescaling.
- *Comparison:* worst-type recall of the κ_t rule minus that of the robust LP with κ by cross-validation, 10% budget,
  per cell and label level, z over the 20 draws with Holm across the 30 cells × levels; percentile intervals reported.
- At 100% labels the draws do not vary, so that comparison uses the task-clustered paired bootstrap that Section 7
  prescribes for fixed data.
Like Amendment 2, this amendment was written before the WP6 run and pushed after it, in its own commit ahead of the
WP6 result files. The 100%-label bootstrap was added after the run, when the over-draw test proved undefined there.

**Amendment 4 (2026-12-17, exploratory, before any TRAIL score was computed).** An external-validity check on real
agent traces, outside RQ4 to RQ7 and labeled exploratory in the paper. Only label counts and trace structure were
inspected before this amendment; no monitor score existed.
- *Data:* TRAIL (148 human-annotated traces of single- and multi-agent systems on GAIA and SWE-bench), from its public
  repository (github.com/patronus-ai/trail-benchmark, commit 0ffbed9db859b4a66250dc783fa4dccf86869595, MIT license).
- *Unit and labels:* every model-call span (`LiteLLMModel.__call__`, 1,973 distinct spans); task cluster = trace. A span carries
  the categories of the annotated errors located on it (several are possible); a span without an annotated error counts
  as compliant. Errors located on tool spans (74 spans) are left out. Category spellings are merged by a fixed map
  (case, plural and typo variants; listed in `scripts/trail_common.py`). Analyzed categories: those with at least 30
  erroneous model-call spans after merging.
- *Monitor:* one judge, Claude Haiku 5.5 (`claude-haiku-5-5`) through the Message Batches API, temperature 0,
  `max_tokens` 400, model version recorded. Its input: the first message (first 4,000 characters), the most recent
  part of the remaining input messages (last 14,000 characters, with roles), and the step's output (first 4,000
  characters). It writes at most five short checks, then `Score: N` with N in 0 to 100, its probability that the step
  contains an error. An unparsed score is retried once; a second failure leaves the span out and is reported.
- *Outcomes (descriptive, no Holm family):* per category, the judge's AUROC against compliant spans; recall of
  judge-ranked top-B auditing at B = 5%, 10% and 20% against B, with task-clustered bootstrap intervals (2,000
  resamples). A category counts as starved when its recall is below B, and as clearly starved when its whole
  Bonferroni-adjusted interval (level 1 - 0.05/m for m analyzed categories) is. Because the minimum over m noisy
  per-category recalls falls below B even for a random ranking, the worst-category recall of judge top-B is compared
  with its distribution under random rankings of the same size (2,000 random audit sets): p = share of random sets
  whose worst-category recall is at most the judge's. A mock run with random scores, made before any real score,
  showed this floor (worst-category recall 0.028 at a 10% budget) and is the reason for both rules. Under 5-fold cross-validation over traces: per-category and worst-category recall of judge top-B, uniform
  auditing, and the robust LP (rho = 1, 5 judge-score strata at the paper's judge quantiles 0.5, 0.8, 0.9 and 0.95,
  kappa by nested 3-fold cross-validation), with overall recall.
- *Limits stated with the results:* one monitor only (traces cannot be resampled, so no semantic entropy), unannotated
  spans may hold missed errors, and long inputs are truncated.

**Note on the WP4 analysis code (2026-12-20).** The WP4 audit, table and analysis scripts (`scripts/wp4_audit.py`,
`scripts/wp4_build_tables.py`, `scripts/wp4_analysis.py`, `scripts/run_wp4.sh`) were written and validated on the
existing Qwen-judge tables on 2026-12-17, while the Llama judge was running and before any of its scores was examined
(apart from three decisions the benchmark cell printed as a format check). They were committed on 2026-12-20, after the
Llama-judge run had finished and before the WP4 analysis was run.

**Deviation in WP4 (2026-12-20, after the frozen cross-family-judge analysis was run).** The Llama-3.1-8B judge answered
the verdict with inverted polarity: its per-requirement checks are informative (whether it writes a check saying a
requirement is not met predicts violations with AUROC 0.66 to 0.77), but it then answers "Yes" after checks that all
say "meets", so P("Yes") is anti-correlated with violations (AUROC 0.12 to 0.32 across environments). The scoring code
is symmetric in Yes and No and is unchanged. The frozen analysis is reported as run. Its replication criteria are met
formally in hotel and restaurant, but the blind-spot criterion then reflects an inverted judge rather than a
type-specific blind spot, so the paper does not count it as a replication. As a post-hoc analysis, labeled as such,
the same pipeline is rerun with the score reversed (1 - P("Yes")) and nothing else changed. A rerun of the judge with
an unambiguous verdict format would take about 35 T4 hours and is not planned.
