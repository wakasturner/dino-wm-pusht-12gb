#!/usr/bin/env bash
# PushT planning eval, one episode per process: upstream's plan.py with the defaults of conf/plan_pusht.yaml (CEM inside
# MPC, 30 CEM steps, 300 samples, goal 5 world-model steps ahead in a dataset trajectory), except n_evals=1,
# planner.max_iter=3 and chunked world-model calls (patches 0003 and 0004).
# Usage: eval_pusht_perep.sh <out_dir> <ckpt_base> <model_name> <model_epoch> <seed> [seed ...]
#   The checkpoint is <ckpt_base>/outputs/<model_name>/checkpoints/model_<model_epoch>.pth. Finished seeds are skipped.
# Environment:
#   PLAN_CEM_CHECK        1 = LENIENT, upstream's scoring (default); 0 = STRICT. See NOTE_eval_protocol.md
#   PLAN_WM_CHUNK         candidate plans per world-model call, default 128. Use 64 if you run out of memory
#   PLAN_MAX_ITER         MPC rounds per episode, default 3
#   PLAN_TIMEOUT          seconds per episode, default 3600
#   CUDA_VISIBLE_DEVICES  default 0
#   locations             see paths.sh
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/paths.sh"
[ $# -ge 5 ] || { sed -n '2,15p' "${BASH_SOURCE[0]}"; exit 2; }
OUT="$(realpath -m "$1")"; CKPT_BASE="$(realpath -m "$2")"; MODEL="$3"; MEPOCH="$4"; shift 4
mkdir -p "$OUT"
CSV="$OUT/results.csv"
[ -f "$CSV" ] || echo "seed,success_rate,rc,wall_s,peak_mem_gb" > "$CSV"

export WANDB_MODE=disabled SDL_VIDEODRIVER=dummy PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PLAN_CEM_CHECK="${PLAN_CEM_CHECK:-1}" PLAN_WM_CHUNK="${PLAN_WM_CHUNK:-128}" PLAN_DECODE_CHUNK="${PLAN_DECODE_CHUNK:-8}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONPATH="$HERE${PYTHONPATH:+:$PYTHONPATH}"  # run configs of projected encoders name harness.encoders
export USE_TF=0 USE_JAX=0 HF_HUB_OFFLINE=1 HF_HOME="${HF_HOME:-$PLAN_DATA_ROOT/hf_home}"
cd "$DINO_WM_ROOT" || exit 2

for S in "$@"; do
  if grep -q "^$S,[01]\.0," "$CSV"; then echo "[eval] seed=$S already done"; continue; fi
  RD="$OUT/ep_seed${S}"
  rm -rf "$RD"; mkdir -p "$RD"
  t0=$(date +%s)
  timeout "${PLAN_TIMEOUT:-3600}" "$PLAN_PYTHON" "$HERE/plan_with_vram.py" \
    --config-name plan_pusht.yaml model_name="$MODEL" model_epoch="$MEPOCH" \
    ckpt_base_path="$CKPT_BASE" seed="$S" n_evals=1 n_plot_samples=1 planner.max_iter="${PLAN_MAX_ITER:-3}" \
    hydra.run.dir="$RD" > "$RD/out.log" 2>&1
  rc=$?
  wall=$(( $(date +%s) - t0 ))
  read -r sr mem < <("$PLAN_PYTHON" - "$RD" <<'PY'
import json, os, sys
rd = sys.argv[1]
try:
    rows = [json.loads(line) for line in open(os.path.join(rd, "logs.json")) if line.strip()]
    sr = [r["final_eval/success_rate"] for r in rows if "final_eval/success_rate" in r][-1]
except Exception:
    sr = "NA"
try:
    mem = json.load(open(os.path.join(rd, "vram.json")))["max_memory_allocated_gb"]
except Exception:
    mem = "NA"
print(sr, mem)
PY
)
  [ $rc -eq 124 ] && sr="TIMEOUT"
  echo "$S,$sr,$rc,$wall,$mem" >> "$CSV"
  echo "[eval] seed=$S rc=$rc success_rate=$sr wall=${wall}s peak=${mem}GB"
  [ $rc -eq 0 ] || echo "[eval] seed=$S failed to run, see $RD/out.log"
done
echo "[eval] DONE -> $CSV"
