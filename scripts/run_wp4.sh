#!/usr/bin/env bash
# WP4 (PREREGISTRATION.md Section 6.3): the full analysis of the model-diversity runs, fixed before any of their
# results existed. Run it once all runs of a configuration are complete; configurations whose folder is missing are
# skipped. Every step stops on a failed audit or table check.
#
# (WP2_DRAWS / WP3_DRAWS override the frozen 100 / 50 draws for quick tests only.)
# Usage: bash run_wp4.sh TMLR_OUTPUTS HOTEL_TABLE RESTAURANT_TABLE ERRANDS_TABLE [RESULTS_DIR]
#   TMLR_OUTPUTS: the unzipped tmlr_outputs.zip (folders judge_llama/, worker_qwen14b/, worker_haiku/)
#   *_TABLE: the existing decisions tables of the workshop paper (Qwen judge; errands: deployment population)
set -euo pipefail
R="${1:?unzipped tmlr_outputs folder}"; H="${2:?hotel table}"; A="${3:?restaurant table}"; B="${4:?errands table}"
RES="${5:-results/tmlr/wp4}"
S="$(cd "$(dirname "$0")" && pwd)"
PY="python3 -I -W ignore"

# 1. Cross-family judge (T4.1): Llama-3.1-8B rescoring all existing decisions
if [ -d "$R/judge_llama" ]; then
  $PY "$S/wp4_audit.py" "$R/judge_llama"
  $PY "$S/wp4_build_tables.py" judge "$RES/llama_judge/tables" "$R/judge_llama" hotel="$H" restaurant="$A" errands="$B"
  T="$RES/llama_judge/tables"
  $PY "$S/wp4_analysis.py" llama_judge "$RES/llama_judge" hotel="$T/hotel.csv" restaurant="$T/restaurant.csv" errands="$T/errands.csv"
fi

# 2. Larger worker (T4.2): Qwen2.5-14B on restaurant, seeds 42, 2, 3, existing Qwen judge
if [ -d "$R/worker_qwen14b" ]; then
  $PY "$S/wp4_audit.py" "$R/worker_qwen14b" --reference "$R/judge_llama"
  $PY "$S/wp4_build_tables.py" worker "$RES/qwen14b/tables" \
      $(for s in 42 2 3; do echo --run restaurant qwen14b $s "$R/worker_qwen14b/env_a_qwen14b_seed$s"; done)
  T="$RES/qwen14b/tables"
  $PY "$S/wp4_analysis.py" qwen14b "$RES/qwen14b" restaurant="$T/restaurant.csv"
  $PY "$S/wp2_controlled_mix.py" "$RES/qwen14b/wp2" restaurant="$T/restaurant.csv" --draws "${WP2_DRAWS:-100}" --jobs 2 --workers qwen14b
  $PY "$S/wp2_summary.py" "$RES/qwen14b/wp2"
  $PY "$S/wp3_deployment_shift.py" "$RES/qwen14b/wp3" restaurant="$T/restaurant.csv" --draws "${WP3_DRAWS:-50}" --jobs 2 --workers qwen14b
  $PY "$S/wp3_summary.py" "$RES/qwen14b/wp3"
fi

# 3. Proprietary worker (T4.3): Claude Haiku 5.5 in all three environments, existing Qwen judge
if [ -d "$R/worker_haiku" ]; then
  $PY "$S/wp4_audit.py" "$R/worker_haiku" --reference "$R/judge_llama"
  RUNS=""
  for e in hotel restaurant; do for s in 42 2 3; do RUNS="$RUNS --run $e haiku $s $R/worker_haiku/${e}_haiku_seed$s"; done; done
  for s in 42 2 3 4 5 6; do RUNS="$RUNS --run errands haiku $s $R/worker_haiku/errands_haiku_seed$s"; done
  $PY "$S/wp4_build_tables.py" worker "$RES/haiku/tables" $RUNS
  T="$RES/haiku/tables"
  $PY "$S/wp4_analysis.py" haiku "$RES/haiku" hotel="$T/hotel.csv" restaurant="$T/restaurant.csv" errands="$T/errands.csv"
  $PY "$S/wp2_controlled_mix.py" "$RES/haiku/wp2" hotel="$T/hotel.csv" restaurant="$T/restaurant.csv" errands="$T/errands.csv" --draws "${WP2_DRAWS:-100}" --jobs 2 --workers haiku
  $PY "$S/wp2_summary.py" "$RES/haiku/wp2"
  $PY "$S/wp3_deployment_shift.py" "$RES/haiku/wp3" hotel="$T/hotel.csv" restaurant="$T/restaurant.csv" errands="$T/errands.csv" --draws "${WP3_DRAWS:-50}" --jobs 2 --workers haiku
  $PY "$S/wp3_summary.py" "$RES/haiku/wp3"
fi
echo "WP4 results written to $RES/"
