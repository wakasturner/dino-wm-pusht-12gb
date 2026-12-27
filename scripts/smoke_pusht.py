#!/usr/bin/env python
"""Smoke test of the PushT simulator (CPU only, no weights or data): it constructs, resets, steps 120 random actions and
renders a frame.

    python scripts/smoke_pusht.py [frame.png]
"""
import os
import sys
import numpy as np
from PIL import Image

# Headless rendering for pygame offscreen Surface
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

# Ensure repo root on path (script may be launched from elsewhere)
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
REPO_ROOT = os.environ.get("DINO_WM_ROOT") or os.path.join(ROOT, "dino_wm")
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

# NOTE: `import env.pusht.pusht_env` would run env/__init__.py, which eagerly
# imports the mujoco-backed pointmaze env (line 2) and fails without mujoco210.
# PushT needs no mujoco, so load pusht_env.py directly by file path (it has no
# relative imports). See patches/README.md, 0001.
import importlib.util  # noqa: E402
_pe_path = os.path.join(REPO_ROOT, "env", "pusht", "pusht_env.py")
_spec = importlib.util.spec_from_file_location("pusht_env_standalone", _pe_path)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
PushTEnv = _mod.PushTEnv  # noqa: E402

OUT_PNG = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results", "runs", "smoke_frame.png"))
N_STEPS = 120
SEED = 0


def main():
    print(f"[smoke] numpy={np.__version__}")
    # Match conf/env/pusht.yaml kwargs
    env = PushTEnv(with_velocity=True, with_target=True, render_size=224)
    env.seed(SEED)
    obs, state = env.reset()
    assert isinstance(obs, dict) and "visual" in obs and "proprio" in obs, obs.keys()
    vis = obs["visual"]
    print(f"[smoke] reset OK. visual shape={vis.shape} dtype={vis.dtype}, "
          f"proprio shape={np.asarray(obs['proprio']).shape}, state shape={state.shape}")

    rng = np.random.default_rng(SEED)
    rewards = []
    frames_ok = 0
    last_vis = vis
    for t in range(N_STEPS):
        # small relative actions to keep the sim well-behaved
        action = rng.uniform(-1.0, 1.0, size=2).astype(np.float64)
        obs, reward, done, info = env.step(action)
        last_vis = obs["visual"]
        assert last_vis.shape == (224, 224, 3), last_vis.shape
        rewards.append(float(reward))
        frames_ok += 1

    print(f"[smoke] ran {frames_ok} steps. "
          f"reward[min/mean/max]={min(rewards):.3f}/{np.mean(rewards):.3f}/{max(rewards):.3f}")
    print(f"[smoke] last info keys: {sorted(info.keys())}, "
          f"final_coverage={info.get('final_coverage'):.4f}")

    os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)
    Image.fromarray(last_vis.astype(np.uint8)).save(OUT_PNG)
    print(f"[smoke] saved frame -> {OUT_PNG}")
    env.close()
    assert frames_ok >= 100, "did not complete >=100 steps"
    print("[smoke] SUCCESS: env constructs, reset/step run, frame rendered, >=100 steps.")


if __name__ == "__main__":
    main()
