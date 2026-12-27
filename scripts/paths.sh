# Sourced by the shell scripts. Same variables and defaults as harness/paths.py (documented there); set any of them to
# keep things outside this repo.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export DINO_WM_ROOT="${DINO_WM_ROOT:-$REPO_ROOT/dino_wm}"
export PLAN_DATA_ROOT="${PLAN_DATA_ROOT:-$REPO_ROOT/data}"
export DATASET_DIR="${DATASET_DIR:-$PLAN_DATA_ROOT/datasets}"
export PLAN_CKPT_BASE="${PLAN_CKPT_BASE:-$PLAN_DATA_ROOT}"
export PLAN_CACHE_ROOT="${PLAN_CACHE_ROOT:-$PLAN_DATA_ROOT/cache}"
# Only the shell scripts use these two:
export PLAN_RESULTS_ROOT="${PLAN_RESULTS_ROOT:-$REPO_ROOT/results/runs}"  # output of the runs, not tracked by git
export PLAN_PYTHON="${PLAN_PYTHON:-python}"                               # python of the dino_wm env, or of the SigLIP venv
