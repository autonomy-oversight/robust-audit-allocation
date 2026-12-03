#!/usr/bin/env bash
# Reproduce every analysis from the raw deviation-pilot runs.
# Usage: bash run_all.sh <path/to/deviation-pilot> [results_dir]
set -euo pipefail
PILOT="${1:?path to the deviation-pilot folder}"
RES="${2:-results}"
S="$(cd "$(dirname "$0")/scripts" && pwd)"

python "$S/feasibility_check.py"      "$PILOT"                           "$RES/feasibility"
python "$S/cv_policies_gate2.py"      "$RES/feasibility/decisions_table.csv" "$RES/cv_policies"
python "$S/plot_cv_policies.py"       "$RES/cv_policies"
python "$S/robust_allocation_lp.py"   "$RES/feasibility/decisions_table.csv" "$RES/robust_allocation"
python "$S/plot_robust_allocation.py" "$RES/robust_allocation"
python "$S/exploration_streams.py"    "$RES/feasibility/decisions_table.csv" "$RES/exploration_streams"
python "$S/plot_exploration_streams.py" "$RES/exploration_streams"
python "$S/policy_selection.py"       "$RES/feasibility/decisions_table.csv" "$RES/policy_selection/hotel" hotel
python "$S/plot_policy_selection.py"  "$RES/policy_selection/hotel"
echo "All results written to $RES/"
# Errands (environment B): build the three population tables (one --run per model, seed and run folder),
# audit them, then run the same analyses on each. Example for the deployment (primary) table:
#   python "$S/build_decisions_table.py" --env errands --unaffected spontaneous \
#       --run qwen 42 RUNDIR_QWEN_42 ... --run llama 3 RUNDIR_LLAMA_3 "$RES/env_b_deployment/decisions_table.csv"
#   python "$S/audit_runs.py" RAW_B_ROOT --table errands="$RES/env_b_deployment/decisions_table.csv"
# Use --unaffected fault_steps (secondary) and --unaffected drop (sensitivity) for the other two populations.
