#!/usr/bin/env python
"""Instrument, don't modify: run upstream plan.py's Hydra main unchanged, then record
torch.cuda.max_memory_allocated into <hydra.run.dir>/vram.json. Run from the upstream repo
dir with the same CLI as plan.py.

PLAN_CEM_CHECK chooses the scoring rule (NOTE_eval_protocol.md):
  1  LENIENT, the default and upstream's behaviour: CEM tries its plan in the simulator after every step and stops at
     the first one that succeeds.
  0  STRICT: the CEM planner gets evaluator=None, so it always runs all its steps, and each MPC round is judged only on
     the plan it executes.

Both modes also write to <hydra.run.dir>, without changing the planning:
  cem_trace.npz  best loss and mean plan after every CEM step
  protocol.json  the rule and planner settings that were really in effect"""
import json
import os
import sys
import time

import runpy  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

PLAN = os.path.join(os.getcwd(), "plan.py")
sys.path.insert(0, os.getcwd())
sys.argv[0] = PLAN

import signal  # noqa: E402

from planning.mpc import MPCPlanner  # noqa: E402  (upstream)

CEM_CHECK = {"1": True, "0": False}[os.environ.get("PLAN_CEM_CHECK", "1")]
planners, trace = [], []


class StepLog:
    """Takes the place of the CEM planner's wandb run, which is disabled here. cem.py calls log() right after each step's
    update, so the caller's `mu` is that step's mean plan."""

    def __init__(self, inner):
        self.inner = inner

    def log(self, d):
        for k in d:
            if k.endswith("/loss"):  # "plan_<round, from 0>/loss"
                mu = sys._getframe(1).f_locals["mu"]
                trace.append((int(k.split("/")[0].split("_")[1]) + 1, d["step"], float(d[k]), mu.detach().cpu().numpy().copy()))
        self.inner.log(d)


_init = MPCPlanner.__init__


def init(self, *args, **kwargs):
    _init(self, *args, **kwargs)
    self.sub_planner.wandb_run = StepLog(self.sub_planner.wandb_run)
    if not CEM_CHECK:
        self.sub_planner.evaluator = None  # only CEM's reference; the MPC judgement keeps its own
    planners.append(self)


MPCPlanner.__init__ = init

# `timeout` sends SIGTERM; turn it into SystemExit so the finally block still records VRAM.
signal.signal(signal.SIGTERM, lambda *_: sys.exit(124))

run_dir = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("hydra.run.dir=")), None)
t0 = time.time()
try:
    runpy.run_path(PLAN, run_name="__main__")  # as `python plan.py ...`: Hydra resolves conf/ next to it
finally:
    if run_dir and torch.cuda.is_available():
        with open(os.path.join(run_dir, "vram.json"), "w") as f:
            json.dump({"max_memory_allocated_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3),
                       "max_memory_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 3),
                       "wall_s": round(time.time() - t0, 1)}, f)
    if run_dir and planners:
        p, c = planners[0], planners[0].sub_planner
        with open(os.path.join(run_dir, "protocol.json"), "w") as f:
            json.dump({"rule": "STRICT" if c.evaluator is None else "LENIENT", "cem_check": c.evaluator is not None,
                       "max_iter": p.max_iter, "rounds_run": p.iter, "opt_steps": c.opt_steps, "eval_every": c.eval_every,
                       "num_samples": c.num_samples, "topk": c.topk, "horizon": c.horizon, "n_taken_actions": p.n_taken_actions,
                       "wm_chunk": int(os.environ.get("PLAN_WM_CHUNK", "64"))}, f)
        if trace:
            np.savez(os.path.join(run_dir, "cem_trace.npz"), round=np.array([t[0] for t in trace]),
                     step=np.array([t[1] for t in trace]), loss=np.array([t[2] for t in trace]), mu=np.stack([t[3] for t in trace]))
