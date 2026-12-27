#!/usr/bin/env python
"""Replay the mean plan of every recorded CEM step in the simulator (CPU only): would it have succeeded?

  python scripts/replay_plans.py --out results/protocol_gap/replay.csv --run "published weights" <strict_dir> [--run ...]

Reads cem_trace.npz and plan_targets.pkl of each episode (written by plan_with_vram.py and plan.py). For a STRICT run this
shows what LENIENT's check would have seen at every step, including the steps after its stop. Images are not rendered; the
physics does not use them. One row per model, seed, MPC round and CEM step:
  check_*    tested as CEM's check does: from the state in which the round starts
  judged_*   tested as the MPC judgement does: replaying the whole episode from its start (in round 1 the same thing)
Success means position error (agent and block together) below 20 and block angle error below 20 degrees. state_dist is what
upstream logs; it also contains the agent's velocity.
Self-test: --verify compares every check and judgement in the run's own log with the replay, to the last printed digit.
--lenient NAME DIR compares the checks LENIENT logged, up to its first stop, with the replay of the STRICT run of the same
model. They match only if both runs had the same plans, so this also works for LENIENT runs without a cem_trace.npz."""
import argparse
import csv
import os
import pickle
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import paths  # noqa: E402,F401  (puts upstream on sys.path)

import numpy as np  # noqa: E402

FRAMESKIP = 5


def make_env():
    from env.pusht.pusht_wrapper import PushTWrapper
    env = PushTWrapper(with_velocity=True, with_target=True)
    env._render_frame = lambda mode: np.zeros((1, 1, 3), np.uint8)
    env.update_env({"shape": "T"})
    return env


def simulate(env, start, plan):
    """Final state after executing normalized plan (T, frameskip * 2) from `start`, exactly as PlanEvaluator does it."""
    import torch
    from datasets.pusht_dset import ACTION_MEAN, ACTION_STD
    actions = (torch.from_numpy(plan).reshape(-1, 2) * ACTION_STD + ACTION_MEAN).numpy()
    return env.rollout(1, start, actions)[1][-1]


def replay_episode(job):
    model, d = job
    d = Path(d)
    env = make_env()
    tgt = pickle.load(open(d / "plan_targets.pkl", "rb"))
    t = np.load(d / "cem_trace.npz")
    start0, goal = tgt["state_0"][0], tgt["state_g"][0]
    seed, rows, done, start = int(d.name.replace("ep_seed", "")), [], [], start0

    def score(final, kind):
        ang = float(np.abs(goal[4] - final[4]))
        r = env.eval_state(goal, final)
        return {f"{kind}_success": int(r["success"]), f"{kind}_position_error": round(float(np.linalg.norm(goal[:4] - final[:4])), 3),
                f"{kind}_angle_error_deg": round(float(np.degrees(min(ang, 2 * np.pi - ang))), 3), f"{kind}_state_dist": str(np.float32(r["state_dist"]))}

    for r in sorted(set(t["round"].tolist())):
        idx = np.flatnonzero(t["round"] == r)
        for i in idx:
            plan = t["mu"][i][0]
            rows.append({"model": model, "seed": seed, "round": r, "step": int(t["step"][i]), **score(simulate(env, start, plan), "check"),
                         **score(simulate(env, start0, np.concatenate(done + [plan])), "judged")})
        done.append(t["mu"][idx[-1]][0])  # the executed plan is the last one of the round
        start = simulate(env, start0, np.concatenate(done))
    return rows


def verify(d, rows):
    """Compare with the numbers the run printed itself. -> (checks compared, judgements compared)"""
    from compare_protocols import parse_log
    rounds, _ = parse_log((d / "out.log").read_text(errors="replace"))
    n = m = 0
    for r, x in enumerate(rounds, 1):
        mine = [q for q in rows if q["round"] == r]
        for (ok, dist), q in zip(x["checks"], mine):
            assert (ok, np.float32(dist)) == (bool(q["check_success"]), np.float32(q["check_state_dist"])), (d, r, q, ok, dist)
            n += 1
        assert (x["judgement"][0], np.float32(x["judgement"][1])) == (bool(mine[-1]["judged_success"]), np.float32(mine[-1]["judged_state_dist"])), (d, r)
        m += 1
    return n, m


def compare_lenient(name, d, by_seed):
    """LENIENT's logged checks up to its first stop against the replayed STRICT plans of the same steps."""
    from compare_protocols import parse_log
    n, seeds, diffs = 0, 0, []
    for seed, rows in sorted(by_seed.items()):
        log = Path(d) / f"ep_seed{seed}" / "out.log"
        if not log.exists():
            continue
        seeds += 1
        replay = {(q["round"], q["step"]): q for q in rows}
        for r, x in enumerate(parse_log(log.read_text(errors="replace"))[0], 1):
            for i, (ok, dist) in enumerate(x["checks"], 1):
                q = replay[(r, i)]
                n += 1
                if (ok, np.float32(dist)) != (bool(q["check_success"]), np.float32(q["check_state_dist"])):
                    diffs.append((seed, r, i, ok, q["check_success"], dist, float(q["check_state_dist"])))
            if x["checks"][-1][0]:
                break  # from here on the two rules have different plans
    print(f"{name}: {n} checks logged by LENIENT on {seeds} seeds, {n - len(diffs)} equal to the replayed STRICT plan of the same step")
    for seed, r, i, ok, ok2, a, b in diffs[:20]:
        print(f"  differs: seed {seed} round {r} step {i}: success {ok} / {bool(ok2)}, distance {a} / {b:.5f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", nargs=2, action="append", required=True, metavar=("NAME", "DIR"))
    ap.add_argument("--lenient", nargs=2, action="append", default=[], metavar=("NAME", "DIR"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    jobs = [(name, str(e)) for name, d in args.run for e in sorted(Path(d).glob("ep_seed*"), key=lambda p: int(p.name[7:])) if (e / "cem_trace.npz").exists()]
    with ProcessPoolExecutor(args.workers) as ex:
        results = list(ex.map(replay_episode, jobs))
    if args.verify:
        n = np.sum([verify(Path(d), rows) for (_, d), rows in zip(jobs, results)], axis=0)
        print(f"verified against the runs' own logs: {n[0]} checks and {n[1]} judgements, all identical")
    for name, d in args.lenient:
        compare_lenient(name, d, {rows[0]["seed"]: rows for (m, _), rows in zip(jobs, results) if m == name})
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, results[0][0].keys(), lineterminator="\n")
        w.writeheader()
        for rows in results:
            w.writerows(rows)
    print(f"{len(jobs)} episodes, {sum(map(len, results))} plans replayed -> {args.out}")


if __name__ == "__main__":
    main()
