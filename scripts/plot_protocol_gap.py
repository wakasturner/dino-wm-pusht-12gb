#!/usr/bin/env python
"""Figure: which CEM steps had a plan that works, for every episode.

  python scripts/plot_protocol_gap.py results/protocol_gap/replay.csv results/protocol_gap/plans_by_step.png [--models "a" "b"]

Input is replay_plans.py's output for STRICT runs, so all 30 steps of every round exist. One panel per model, one row per
episode, one cell per CEM step, blue if the plan of that step reaches the goal. LENIENT stops at the first blue cell of a
row. STRICT is judged on the last cell of the round. Rows are sorted by the first blue cell. Also prints the counts behind it."""
import argparse
import csv
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, MUTED, WORKS, FAILS = "#191919", "#666666", "#257de0", "#e6e6e6"
STEPS = 30

ap = argparse.ArgumentParser()
ap.add_argument("replay_csv")
ap.add_argument("out_png")
ap.add_argument("--models", nargs="*", help="default: all models with 30 episodes, or all if there are none")
ap.add_argument("--titles", nargs="*")
args = ap.parse_args()
ok = defaultdict(lambda: defaultdict(dict))  # model -> seed -> step -> works, round 1 only
for r in csv.DictReader(open(args.replay_csv)):
    if r["round"] == "1":
        ok[r["model"]][int(r["seed"])][int(r["step"])] = r["check_success"] == "1"
models = args.models or [m for m in ok if len(ok[m]) >= 30] or list(ok)
titles = args.titles or models

rows_max = max(len(ok[m]) for m in models)
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
fig, axes = plt.subplots(1, len(models), figsize=(3.55 * len(models) + 0.35, 0.112 * rows_max + 1.25), squeeze=False)
for ax, m, title in zip(axes[0], models, titles):
    eps = ok[m]
    assert all(sorted(v) == list(range(1, STEPS + 1)) for v in eps.values()), "every episode needs all steps of round 1"
    first = {s: next((i for i in range(1, STEPS + 1) if v[i]), STEPS + 1) for s, v in eps.items()}
    order = sorted(eps, key=lambda s: (first[s], s))
    ever = [sum(first[s] <= i for s in eps) for i in range(1, STEPS + 1)]
    now = [sum(v[i] for v in eps.values()) for i in range(1, STEPS + 1)]
    lost = {s: [i for i in range(first[s] + 1, STEPS + 1) if not eps[s][i]] for s in order}
    print(f"{m}, round 1, {len(eps)} episodes\n  a plan of this step or an earlier one works: {ever}\n  the plan of this step works:                {now}\n"
          f"  steps without a working plan after the first working one: { {s: x for s, x in lost.items() if x} }")
    for y, s in enumerate(order):
        for i in range(1, STEPS + 1):
            ax.add_patch(plt.Rectangle((i - 0.45, y - 0.42), 0.9, 0.84, color=WORKS if eps[s][i] else FAILS, lw=0))
    ax.set_xlim(0.4, STEPS + 0.6)
    ax.set_ylim(len(order) - 0.4, -0.6)
    ax.set_xticks([1, 5, 10, 15, 20, 25, 30])
    ax.set_yticks(range(len(order)), order, fontsize=6)
    ax.set_xlabel("CEM step")
    ax.set_title(title, fontsize=9.5, loc="left", color=INK, pad=5)
    ax.tick_params(length=0, pad=2)
    for side in ax.spines.values():
        side.set_visible(False)
axes[0][0].set_ylabel("episode (seed)")
fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=WORKS, lw=0, label="plan of this step works"), plt.Rectangle((0, 0), 1, 1, color=FAILS, lw=0, label="does not work")],
           loc="upper left", bbox_to_anchor=(0.07, 1.0), ncol=2, frameon=False, fontsize=9, handlelength=0.9, handleheight=0.9, columnspacing=1.6)
fig.tight_layout(rect=(0, 0, 1, 0.94), w_pad=2.0)
fig.savefig(args.out_png, dpi=200, facecolor="white", metadata={"Software": None})
print("->", args.out_png)
