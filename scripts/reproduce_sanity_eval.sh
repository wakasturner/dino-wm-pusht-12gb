#!/usr/bin/env bash
# The sanity eval in one command: the published PushT weights on seeds 1-30 with upstream's scoring (LENIENT), then an
# episode-by-episode comparison with our run (results/protocol_gap/episodes.csv). About 36 minutes on an RTX 4070 Ti.
# Usage: reproduce_sanity_eval.sh [seed ...]       a one-minute test: reproduce_sanity_eval.sh 30 3
set -eu
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/paths.sh"
[ $# -gt 0 ] || set -- $(seq 1 30)

need() { [ -e "$1" ] || { echo "missing: $1 ($2)" >&2; exit 1; }; }
need "$DINO_WM_ROOT/plan.py" "upstream clone, README step 1"
grep -q PLAN_WM_CHUNK "$DINO_WM_ROOT/planning/cem.py" || { echo "the patches are not applied in $DINO_WM_ROOT (README step 1)" >&2; exit 1; }
need "$DATASET_DIR/pusht_noise/val" "PushT dataset, README step 4"
need "$PLAN_CKPT_BASE/outputs/pusht/checkpoints/model_latest.pth" "published PushT weights, README step 4"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" "$PLAN_PYTHON" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 'no usable GPU: is the dino_wm env active, and CUDA_VISIBLE_DEVICES right?')"

OUT="$PLAN_RESULTS_ROOT/published_lenient"
PLAN_CEM_CHECK=1 "$HERE/eval_pusht_perep.sh" "$OUT" "$PLAN_CKPT_BASE" pusht latest "$@"
"$PLAN_PYTHON" "$HERE/check_against_reference.py" "$OUT"
