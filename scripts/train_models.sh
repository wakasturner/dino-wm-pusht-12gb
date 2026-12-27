#!/usr/bin/env bash
# The exact training recipes of our own predictors. Not needed for the evals. They were run on a 16 GB RTX A4000 and have
# not been repeated on the 12 GB card (peak memory was 3 to 5 GB). Each needs its feature caches first (cache_features.py).
# Usage: train_models.sh m3_bf16 | m3_fp32 | m5_dinov2 | m5_siglip      (interrupted runs resume)
#   m3_*  DINOv2, all 18 685 training episodes, 123 858 steps = 2 epochs, the step count stored in the published checkpoint
#   m5_*  first 2 048 training episodes, 20 000 steps, same recipe for both encoders. m5_siglip needs the SigLIP venv
set -eu
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/paths.sh"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" WANDB_MODE=disabled USE_TF=0 USE_JAX=0
FULL="--epochs 2 --seed 0 --attn sdpa --micro-batch 32 --num-workers 8 --log-every 500 --val-every 10000 --save-every 5000"
SUBSET="--n-rollout 2048 --epochs 100 --max-steps 20000 --seed 0 --precision bf16 --attn sdpa --micro-batch 32 --num-workers 6 --log-every 500 --val-every 5000 --save-every 5000"
case "${1:-}" in
  m3_bf16)   "$PLAN_PYTHON" "$HERE/train_predictor.py" --run m3_dinov2_bf16_s0 --encoder dinov2_vits14 --precision bf16 $FULL ;;
  m3_fp32)   "$PLAN_PYTHON" "$HERE/train_predictor.py" --run m3_dinov2_fp32_s0 --encoder dinov2_vits14 --precision fp32 $FULL ;;
  m5_dinov2) "$PLAN_PYTHON" "$HERE/train_predictor.py" --run m5_dinov2_bf16_n2048 --encoder dinov2_vits14 $SUBSET ;;
  m5_siglip) "$PLAN_PYTHON" "$HERE/train_predictor.py" --run m5_siglip_bf16_n2048 --encoder siglip_b16_224 $SUBSET ;;
  *) sed -n '2,8p' "${BASH_SOURCE[0]}"; exit 2 ;;
esac
