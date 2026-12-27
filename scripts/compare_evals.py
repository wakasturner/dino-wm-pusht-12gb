"""Paired, per-episode comparison of two eval_pusht_perep.sh output dirs: outcome, planning steps, distance to goal
after every step, and whether start/goal/images are the same. Needs the dino_wm env, no GPU.

  python scripts/compare_evals.py <old_dir> <new_dir> [out.json]
"""
import csv
import json
import pickle
import re
import statistics as st
import sys
from math import comb
from pathlib import Path

import numpy as np
import torch


def load(d):
    out = {}
    for r in csv.DictReader(open(d / "results.csv")):
        s = int(r["seed"])
        e = d / f"ep_seed{s}"
        if r["success_rate"] not in ("0.0", "1.0"):
            print(f"{d.name} seed {s}: not a result: {r}")
            continue
        fin = [x for x in map(json.loads, (e / "logs.json").read_text().splitlines()) if "final_eval/success_rate" in x][-1]
        txt = (e / "out.log").read_text()
        rounds = len(re.findall(r"^MPC iter", txt, re.M))
        dists = [float(x) for x in re.findall(r"'state_dist': array\(\[([\d.e+-]+)", txt)]
        last_round = txt.split("MPC iter")[-2] if rounds else ""
        last_steps = len(re.findall(r"^Success rate", last_round, re.M)) - (1 if rounds > 1 else 0)
        out[s] = dict(succ=fin["final_eval/success_rate"], dist=fin["final_eval/mean_state_dist"],
                      cem_steps=len(dists) - rounds - 1, last_round_steps=last_steps, rounds=rounds, wall=int(r["wall_s"]),
                      mem=float(r["peak_mem_gb"]), dists=dists,
                      tgt=pickle.load(open(e / "plan_targets.pkl", "rb")))
    return out


def same(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, torch.Tensor):
        a, b = a.numpy(), b.numpy()
    return bool(np.array_equal(np.asarray(a), np.asarray(b)))


def maxdiff(a, b):
    if isinstance(a, dict):
        return {k: maxdiff(a[k], b[k]) for k in a}
    if isinstance(a, torch.Tensor):
        a, b = a.numpy(), b.numpy()
    return float(np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)).max())


def wilson(k, n, z=1.96):
    p = k / n
    c, h = (p + z * z / (2 * n)) / (1 + z * z / n), z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / (1 + z * z / n)
    return round(c - h, 3), round(c + h, 3)


old, new = load(Path(sys.argv[1])), load(Path(sys.argv[2]))
seeds = sorted(old.keys() & new.keys())
print(f"{'seed':>4} {'old':>4} {'new':>4} {'old_dist':>9} {'new_dist':>9} {'old_steps':>9} {'new_steps':>9} "
      f"{'step1_old':>10} {'step1_new':>10} {'same_goal':>9} {'old_s':>6} {'new_s':>6}")
tgt_bad = {}
for s in seeds:
    o, n = old[s], new[s]
    ok = all(same(o["tgt"][k], n["tgt"][k]) for k in o["tgt"])
    if not ok:
        tgt_bad[s] = {k: maxdiff(o["tgt"][k], n["tgt"][k]) for k in o["tgt"] if not same(o["tgt"][k], n["tgt"][k])}
    print(f"{s:>4} {o['succ']:>4.0f} {n['succ']:>4.0f} {o['dist']:>9.2f} {n['dist']:>9.2f} {o['cem_steps']:>9} {n['cem_steps']:>9} "
          f"{o['dists'][0]:>10.3f} {n['dists'][0]:>10.3f} {str(ok):>9} {o['wall']:>6} {n['wall']:>6}")
ko, kn, N = sum(old[s]["succ"] for s in seeds), sum(new[s]["succ"] for s in seeds), len(seeds)
b = [s for s in seeds if old[s]["succ"] > new[s]["succ"]]
c = [s for s in seeds if new[s]["succ"] > old[s]["succ"]]
m = len(b) + len(c)
p = min(1.0, 2 * sum(comb(m, i) for i in range(min(len(b), len(c)) + 1)) / 2 ** m) if m else 1.0
print(f"\nN={N}  old {int(ko)}/{N}={ko/N:.3f}  new {int(kn)}/{N}={kn/N:.3f}  new Wilson95={wilson(kn, N)}")
print("failed new:", [s for s in seeds if not new[s]["succ"]], " failed old:", [s for s in seeds if not old[s]["succ"]])
print(f"discordant: old-only {b}, new-only {c}, McNemar exact p={p:.3f}")
print("start/goal/obs identical on all seeds:", not tgt_bad, tgt_bad or "")
rel = [abs(old[s]["dists"][0] - new[s]["dists"][0]) for s in seeds]
print(f"step-1 plan, final state distance |old-new|: median {st.median(rel):.4f} max {max(rel):.4f}")
print(f"wall s: old median {st.median(old[s]['wall'] for s in seeds)} total {sum(old[s]['wall'] for s in seeds)}; "
      f"new median {st.median(new[s]['wall'] for s in seeds)} total {sum(new[s]['wall'] for s in seeds)}")
print(f"s per CEM step (episodes with >=60 steps): old {st.median([old[s]['wall']/old[s]['cem_steps'] for s in seeds if old[s]['cem_steps']>=60] or [0]):.2f}, "
      f"new {st.median([new[s]['wall']/new[s]['cem_steps'] for s in seeds if new[s]['cem_steps']>=60] or [0]):.2f}")
print(f"peak VRAM GB: old {max(old[s]['mem'] for s in seeds)}, new {max(new[s]['mem'] for s in seeds)}")
sv = [s for s in seeds if new[s]["succ"]]
print(f"solved episodes, CEM steps (of 30) used in the round that solved them, new: {sorted(new[s]['last_round_steps'] for s in sv)}")
diffs = [abs(a - b) for s in seeds for a, b in zip(old[s]["dists"], new[s]["dists"])]
same_len = all(len(old[s]["dists"]) == len(new[s]["dists"]) for s in seeds)
print(f"distance to goal at every simulator check: {len(diffs)} compared, max |old-new| {max(diffs)}, same number of checks: {same_len}")
if len(sys.argv) > 3:
    json.dump({s: {"old": {k: v for k, v in old[s].items() if k != "tgt"}, "new": {k: v for k, v in new[s].items() if k != "tgt"}} for s in seeds},
              open(sys.argv[3], "w"), indent=1)
