#!/usr/bin/env python
"""Compare a run of the published weights, or of one of our checkpoints, with our results, episode by episode.

  python scripts/check_against_reference.py <run_dir> [--rule LENIENT|STRICT] [--model m3_dinov2_bf16_s0]

<run_dir> is an output folder of eval_pusht_perep.sh; the reference is results/protocol_gap/episodes.csv. Two different
GPU models gave us the same outcomes, but a third may not: small numeric differences can change single episodes."""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_protocols import load_run  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("run_dir")
ap.add_argument("--rule", choices=["LENIENT", "STRICT"], default="LENIENT")
ap.add_argument("--model", default="published weights", help="name in the reference file")
args = ap.parse_args()
k = args.rule.lower()
ref_file = Path(__file__).resolve().parents[1] / "results" / "protocol_gap" / "episodes.csv"
ref = {int(r["seed"]): r for r in csv.DictReader(open(ref_file)) if r["model"] == args.model}
run = load_run(Path(args.run_dir), args.rule)
seeds = sorted(run.keys() & ref.keys())
if not seeds:
    sys.exit(f"no finished episodes in {args.run_dir} that are also in the reference")
outcome, dist = 0, 0
for s in seeds:
    ours, d = ref[s][f"{k}_success"] == "1", float(ref[s][f"{k}_final_dist"])
    same_outcome, same_dist = run[s]["success"] == ours, abs(run[s]["dist"] - d) <= 1e-4 * d
    outcome, dist = outcome + same_outcome, dist + same_dist
    if not (same_outcome and same_dist):
        print(f"seed {s}: success {run[s]['success']} (ours {ours}), final distance {run[s]['dist']:.3f} (ours {d:.3f})")
n, mine, theirs = len(seeds), sum(run[s]["success"] for s in seeds), sum(int(ref[s][f"{k}_success"]) for s in seeds)
print(f"{args.rule}, {n} episodes: you solved {mine}, we solved {theirs}")
print(f"same outcome: {outcome}/{n}   same final distance: {dist}/{n}")
sys.exit(0 if outcome == n else 1)
