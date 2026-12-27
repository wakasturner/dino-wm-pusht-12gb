"""Where things are. Every location can be set with an environment variable; the defaults are folders inside this repo.
scripts/paths.sh has the same variables and defaults for the shell scripts.

  DINO_WM_ROOT     patched clone of the upstream repo          default <repo>/dino_wm
  PLAN_DATA_ROOT   everything large                            default <repo>/data
  DATASET_DIR      datasets (upstream's own variable)          default $PLAN_DATA_ROOT/datasets
  PLAN_CKPT_BASE   checkpoints are in <this>/outputs/<model>   default $PLAN_DATA_ROOT
  PLAN_CACHE_ROOT  feature caches, needed only for training    default $PLAN_DATA_ROOT/cache
  PLAN_SIGLIP_DIR  SigLIP weights, needed only for that arm    default $PLAN_DATA_ROOT/weights/siglip-base-patch16-224
"""
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def _path(var, default):
    return Path(os.environ.get(var) or default).expanduser().resolve()


UPSTREAM = _path("DINO_WM_ROOT", REPO / "dino_wm")
DATA = _path("PLAN_DATA_ROOT", REPO / "data")
DATASET_DIR = _path("DATASET_DIR", DATA / "datasets")
CKPT_BASE = _path("PLAN_CKPT_BASE", DATA)
CACHE_ROOT = _path("PLAN_CACHE_ROOT", DATA / "cache")
SIGLIP_DIR = _path("PLAN_SIGLIP_DIR", DATA / "weights" / "siglip-base-patch16-224")

if str(UPSTREAM) not in sys.path:
    sys.path.insert(0, str(UPSTREAM))
os.environ.setdefault("DATASET_DIR", str(DATASET_DIR))


def require_pinned_gpu():
    """Exactly one GPU must be pinned, and it must exist. Without this check a wrong index silently means CPU."""
    import torch
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not cvd.isdigit():
        raise SystemExit(f"refusing to run: CUDA_VISIBLE_DEVICES={cvd!r}; pin to one GPU, e.g. CUDA_VISIBLE_DEVICES=0")
    if not torch.cuda.is_available():
        raise SystemExit(f"refusing to run: GPU {cvd} is not usable on this machine")


def upstream_commit() -> str:
    head = (UPSTREAM / ".git" / "HEAD").read_text().strip()
    if head.startswith("ref:"):
        return (UPSTREAM / ".git" / head.split()[1]).read_text().strip()
    return head
