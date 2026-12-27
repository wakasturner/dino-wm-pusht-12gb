#!/usr/bin/env bash
# Run a command detached from this terminal, pinned to one GPU, so it survives a lost session.
# Usage: [GPU=0] launch_detached.sh <logfile> <cmd...>      (activate the dino_wm env first)
# Refuses to start if another compute process is on that GPU: an eval that shares its GPU with a training run is about
# five times slower and slows the training down too. Desktop daemons matching GPU_IGNORE are not counted.
set -eu
source "$(dirname "${BASH_SOURCE[0]}")/paths.sh"
LOG="$1"; shift
GPU="${GPU:-0}"
UUID=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v i="$GPU" '$1==i{print $2}')
[ -n "$UUID" ] || { echo "refusing: no GPU $GPU on this machine" >&2; exit 1; }
BUSY=""
for pid in $(nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader | awk -F', ' -v u="$UUID" '$2==u{print $1}'); do
  ps -o args= -p "$pid" | grep -qE "${GPU_IGNORE:-gnome-remote-desktop}" || BUSY="$BUSY $pid"
done
[ -z "$BUSY" ] || { echo "refusing: other compute process(es) on GPU $GPU:$BUSY" >&2; exit 1; }
mkdir -p "$(dirname "$LOG")"
echo "[launch] $(date -Is) GPU=$GPU $*" >> "$LOG"
CUDA_VISIBLE_DEVICES="$GPU" setsid nohup "$@" >> "$LOG" 2>&1 < /dev/null &
echo "launched pid $! on GPU $GPU -> $LOG"
