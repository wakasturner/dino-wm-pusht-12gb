#!/usr/bin/env bash
# LENIENT vs STRICT (NOTE_eval_protocol.md) for the published weights on seeds 1-30: both evals, the comparison, a replay of
# every recorded plan on the CPU, and the figure. Results go to results/runs/protocol_gap/.
# About 36 minutes LENIENT plus 98 minutes STRICT on an RTX 4070 Ti. Best started detached:
#   scripts/launch_detached.sh results/runs/protocol_gap.log scripts/run_protocol_gap.sh
# Usage: [SEEDS="1 2 3"] run_protocol_gap.sh [model ...]     default model: pusht, the published weights.
# A model is a folder in $PLAN_CKPT_BASE/outputs. Finished episodes are skipped, so it can be started again any time.
set -eu
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/paths.sh"
[ $# -gt 0 ] || set -- pusht
GAP="$PLAN_RESULTS_ROOT/protocol_gap"
mkdir -p "$GAP"
pairs=(); runs=()
for MODEL in "$@"; do
  NAME="$MODEL"; DIR="$PLAN_RESULTS_ROOT/$MODEL"
  if [ "$MODEL" = pusht ]; then NAME="published weights"; DIR="$PLAN_RESULTS_ROOT/published"; fi  # as in reproduce_sanity_eval.sh
  for CHECK in 1 0; do
    [ $CHECK = 1 ] && OUT="${DIR}_lenient" || OUT="${DIR}_strict"
    echo "[protocol gap $(date '+%F %T')] $NAME -> $OUT"
    PLAN_CEM_CHECK=$CHECK "$HERE/eval_pusht_perep.sh" "$OUT" "$PLAN_CKPT_BASE" "$MODEL" latest ${SEEDS:-$(seq 1 30)}
  done
  pairs+=(--pair "$NAME" "${DIR}_lenient" "${DIR}_strict"); runs+=(--run "$NAME" "${DIR}_strict" --lenient "$NAME" "${DIR}_lenient")
done
"$PLAN_PYTHON" "$HERE/compare_protocols.py" --out "$GAP" "${pairs[@]}"
"$PLAN_PYTHON" "$HERE/replay_plans.py" --verify --out "$GAP/replay.csv" "${runs[@]}"
"$PLAN_PYTHON" "$HERE/plot_protocol_gap.py" "$GAP/replay.csv" "$GAP/plans_by_step.png"
