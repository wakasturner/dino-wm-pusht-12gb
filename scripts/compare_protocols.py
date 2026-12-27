#!/usr/bin/env python
"""LENIENT vs STRICT scoring of the same model on the same episodes (rules: NOTE_eval_protocol.md).

  python scripts/compare_protocols.py --out results/protocol_gap \
      --pair "published weights" <lenient_dir> <strict_dir> [--pair "..." <lenient_dir> <strict_dir> ...]

Each dir is the output of eval_pusht_perep.sh. Writes to --out:
  episodes.csv   one row per model and seed
  summary.json   everything in the tables
  summary.md     the tables
Also tests what the code says must hold (section "Checks"). Needs the dino_wm env, no GPU."""
import argparse
import csv
import json
import pickle
import re
import statistics as st
from math import comb
from pathlib import Path

import numpy as np

OPT_STEPS, MAX_ROUNDS = 30, 3
TOKEN = re.compile(r"^(MPC iter \d+ Eval|\{'success': array\(\[ *(True|False)\]\), 'state_dist': array\(\[([\d.e+-]+))", re.M)


def parse_log(txt):
    """out.log -> (rounds, final). Each round: the checks CEM made and the judgement after it, as (success, distance).
    Order in the log: CEM's checks, "MPC iter", that round's judgement, ..., and one final evaluation at the end."""
    rounds, checks, judging = [], [], False
    for m in TOKEN.finditer(txt):
        if m.group(1).startswith("MPC iter"):
            judging = True
            continue
        result = (m.group(2) == "True", float(m.group(3)))
        if judging:
            rounds.append({"checks": checks, "judgement": result})
            checks, judging = [], False
        else:
            checks.append(result)
    assert len(checks) == 1, f"expected exactly the final evaluation after the last round, got {len(checks)} results"
    return rounds, checks[0]


def load_episode(d, row):
    rounds, final = parse_log((d / "out.log").read_text(errors="replace"))
    # the same numbers from the second log, which the planner writes itself
    logs = [json.loads(line) for line in (d / "logs.json").read_text().splitlines() if line.strip()]
    mpc = [(r["mpc/success_rate"] == 1.0, r["mpc/mean_state_dist"]) for r in logs if "mpc/success_rate" in r]
    assert [a for a, _ in mpc] == [r["judgement"][0] for r in rounds], (d, "logs disagree on success")
    assert np.allclose([b for _, b in mpc], [r["judgement"][1] for r in rounds], rtol=1e-5), (d, "logs disagree on distance")
    assert final == rounds[-1]["judgement"], (d, "final evaluation differs from the last judgement")
    assert final[0] == (float(row["success_rate"]) == 1.0), (d, "results.csv disagrees with the log")
    prot = json.loads((d / "protocol.json").read_text()) if (d / "protocol.json").exists() else {}
    trace = np.load(d / "cem_trace.npz") if (d / "cem_trace.npz").exists() else None
    if trace is not None:
        trace = {k: trace[k] for k in trace.files}
        for r, x in enumerate(rounds, 1):  # every check belongs to one recorded CEM step
            assert not x["checks"] or len(x["checks"]) == int((trace["round"] == r).sum()), (d, r, "trace and log disagree")
    rule = "LENIENT" if any(r["checks"] for r in rounds) else "STRICT"
    assert prot.get("rule", rule) == rule, (d, "protocol.json disagrees with the log")
    if rule == "STRICT":
        assert trace is not None and all(int((trace["round"] == r).sum()) == OPT_STEPS for r in range(1, len(rounds) + 1)), (d, "STRICT round with fewer than all CEM steps")
        cem_steps = OPT_STEPS * len(rounds)
    else:
        for x in rounds:  # a CEM run ends at the first passed check or after all steps, never otherwise
            passed = [i for i, c in enumerate(x["checks"], 1) if c[0]]
            assert passed in ([], [len(x["checks"])]) and (passed or len(x["checks"]) == OPT_STEPS), (d, "unexpected end of a CEM run")
        cem_steps = sum(len(x["checks"]) for x in rounds)
    solved = next((r for r, x in enumerate(rounds, 1) if x["judgement"][0]), None)
    return {
        "rule": rule, "success": final[0], "solved_round": solved, "rounds": rounds, "dist": final[1], "cem_steps": cem_steps,
        "stop_step": len(rounds[solved - 1]["checks"]) if solved and rule == "LENIENT" else None,
        "false_passes": [(r, len(x["checks"])) for r, x in enumerate(rounds, 1) if x["checks"] and x["checks"][-1][0] and not x["judgement"][0]],
        "wall": int(row["wall_s"]), "mem": float(row["peak_mem_gb"]), "chunk": prot.get("wm_chunk"), "trace": trace,
        "targets": pickle.load(open(d / "plan_targets.pkl", "rb"))}


def load_run(d, rule):
    rows = {int(r["seed"]): r for r in csv.DictReader(open(d / "results.csv"))}  # a repeated seed: the last row counts
    out = {}
    for s, r in sorted(rows.items()):
        if r["success_rate"] not in ("0.0", "1.0"):
            print(f"WARNING {d} seed {s} has no result: {dict(r)}")
            continue
        out[s] = load_episode(d / f"ep_seed{s}", r)
        assert out[s]["rule"] == rule, f"{d} seed {s} was run as {out[s]['rule']}, expected {rule}"
    return out


def same(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    return bool(np.array_equal(np.asarray(a), np.asarray(b)))


def wilson(k, n, z=1.959964):
    p, den = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / den, z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / den
    return [round(max(0.0, c - h), 3), round(min(1.0, c + h), 3)]


def mcnemar(b, c):
    """Exact two-sided McNemar test: b and c are the numbers of discordant pairs in each direction."""
    n = b + c
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2**n) if n else 1.0


def compare(name, L, S):
    seeds = sorted(L.keys() & S.keys())
    n = len(seeds)
    by_round = lambda R: [sum(1 for s in seeds if R[s]["solved_round"] and R[s]["solved_round"] <= r) for r in range(1, MAX_ROUNDS + 1)]  # noqa: E731
    kl, ks = by_round(L)[-1], by_round(S)[-1]
    only_l = [s for s in seeds if L[s]["success"] and not S[s]["success"]]
    only_s = [s for s in seeds if S[s]["success"] and not L[s]["success"]]
    stops = [(s, L[s]["solved_round"], L[s]["stop_step"]) for s in seeds if L[s]["success"]]
    steps = sorted(x[2] for x in stops)
    never = [s for s in seeds if not any(c[0] for x in L[s]["rounds"] for c in x["checks"])]  # LENIENT never stopped early
    traced = [s for s in seeds if L[s]["trace"] is not None]

    def shared_path(s):  # identical noise -> identical loss and mean plan at every step until LENIENT's first stop
        first = next((r for r, x in enumerate(L[s]["rounds"], 1) if x["checks"][-1][0]), MAX_ROUNDS)
        a, b = L[s]["trace"], S[s]["trace"]
        m = int((a["round"] <= first).sum())
        return m, m <= len(b["step"]) and all(np.array_equal(a[k][:m], b[k][:m]) for k in ("round", "step", "loss", "mu"))

    paths = {s: shared_path(s) for s in traced}
    checks = {
        "start, goal and images identical under both rules": all(same(L[s]["targets"], S[s]["targets"]) for s in seeds),
        "no STRICT success in round 1 without a LENIENT success in round 1":
            all(L[s]["solved_round"] == 1 for s in seeds if S[s]["solved_round"] == 1),
        "episodes in which LENIENT never stopped early have the same outcome after every round under STRICT":
            all([x["judgement"][0] for x in L[s]["rounds"]] == [x["judgement"][0] for x in S[s]["rounds"]] for s in never),
        "same loss and mean plan at every CEM step until LENIENT stops": all(ok for _, ok in paths.values()) if traced else None}
    # exactly 0 if both runs are from the same machine; two GPU models can round differently
    dist_diff = max([abs(x["judgement"][1] - y["judgement"][1]) for s in never for x, y in zip(L[s]["rounds"], S[s]["rounds"])], default=0.0)
    detail = {"never_stopped_early": never, "never_stopped_early_max_dist_diff": round(dist_diff, 5), "shared_path_seeds": len(traced), "shared_path_steps": sum(m for m, _ in paths.values())}
    return {
        "model": name, "n": n, "seeds": seeds,
        "lenient": {"success": kl, "rate": round(kl / n, 3), "wilson95": wilson(kl, n), "after_round": by_round(L),
                    "failed_seeds": [s for s in seeds if not L[s]["success"]],
                    "median_final_dist": round(st.median(L[s]["dist"] for s in seeds), 1),
                    "median_wall_s": st.median(L[s]["wall"] for s in seeds), "total_wall_s": sum(L[s]["wall"] for s in seeds)},
        "strict": {"success": ks, "rate": round(ks / n, 3), "wilson95": wilson(ks, n), "after_round": by_round(S),
                   "failed_seeds": [s for s in seeds if not S[s]["success"]],
                   "median_final_dist": round(st.median(S[s]["dist"] for s in seeds), 1),
                   "median_wall_s": st.median(S[s]["wall"] for s in seeds), "total_wall_s": sum(S[s]["wall"] for s in seeds)},
        "lenient_only_seeds": only_l, "strict_only_seeds": only_s, "mcnemar_p": mcnemar(len(only_l), len(only_s)),
        "outcome_changed_wilson95": wilson(len(only_l) + len(only_s), n),
        "stop_steps": {"by_seed": [list(x) for x in stops], "median": st.median(steps), "min": steps[0], "max": steps[-1],
                       "bins": {f"{a}-{b}": sum(1 for x in steps if a <= x <= b) for a, b in ((1, 3), (4, 6), (7, 10), (11, 20), (21, 30))},
                       "solved_in_round": [sum(1 for x in stops if x[1] == r) for r in range(1, MAX_ROUNDS + 1)]},
        "lenient_passed_check_but_failed_judgement": [[s, *fp] for s in seeds for fp in L[s]["false_passes"]],
        "wm_chunks": {"lenient": sorted({str(L[s]["chunk"]) for s in seeds}), "strict": sorted({str(S[s]["chunk"]) for s in seeds})},
        "checks": checks, "checks_detail": detail}


def markdown(res):
    ci = lambda x: f"[{x[0]:.2f}, {x[1]:.2f}]"  # noqa: E731
    seeds = lambda x: ", ".join(map(str, x)) or "none"  # noqa: E731
    out = ["# LENIENT vs STRICT", "", "Written by `scripts/compare_protocols.py`. Rules: `NOTE_eval_protocol.md`.", "",
           "## Success", "", "| model | n | LENIENT | 95 % Wilson | STRICT | 95 % Wilson | solved only under LENIENT | only under STRICT | McNemar p |",
           "|---|---|---|---|---|---|---|---|---|"]
    for r in res:
        L, S = r["lenient"], r["strict"]
        out.append(f"| {r['model']} | {r['n']} | {L['success']}/{r['n']} = {L['rate']:.3f} | {ci(L['wilson95'])} | {S['success']}/{r['n']} = {S['rate']:.3f} | "
                   f"{ci(S['wilson95'])} | {seeds(r['lenient_only_seeds'])} | {seeds(r['strict_only_seeds'])} | {r['mcnemar_p']:.3g} |")
    out += ["", "## Episodes solved after each MPC round", "", "| model | rule | round 1 | round 2 | round 3 |", "|---|---|---|---|---|"]
    for r in res:
        for rule in ("lenient", "strict"):
            out.append(f"| {r['model']} | {rule.upper()} | " + " | ".join(f"{k}/{r['n']}" for k in r[rule]["after_round"]) + " |")
    out += ["", "## Final distance and time per episode", "",
            "Distance is upstream's `state_dist`, which includes the agent's velocity; success does not.", "",
            "| model | median distance LENIENT | STRICT | median seconds LENIENT | STRICT | total minutes LENIENT | STRICT |", "|---|---|---|---|---|---|---|"]
    for r in res:
        L, S = r["lenient"], r["strict"]
        out.append(f"| {r['model']} | {L['median_final_dist']} | {S['median_final_dist']} | {L['median_wall_s']:g} | {S['median_wall_s']:g} | "
                   f"{L['total_wall_s'] / 60:.0f} | {S['total_wall_s'] / 60:.0f} |")
    bins = list(res[0]["stop_steps"]["bins"])
    out += ["", "## CEM step at which LENIENT stopped (solved episodes, step within the round that solved them)", "",
            "| model | median | min | max | " + " | ".join(f"steps {b}" for b in bins) + " | solved in round 1 / 2 / 3 |", "|---" * (5 + len(bins)) + "|"]
    for r in res:
        x = r["stop_steps"]
        out.append(f"| {r['model']} | {x['median']:g} | {x['min']} | {x['max']} | " + " | ".join(str(x["bins"][b]) for b in bins)
                   + " | " + " / ".join(map(str, x["solved_in_round"])) + " |")
    out += ["", "## Checks", ""]
    for r in res:
        out.append(f"**{r['model']}**")
        for k, v in r["checks"].items():
            out.append(f"- {'not testable (no trace for LENIENT)' if v is None else 'yes' if v else '**NO**'}: {k}")
        d = r["checks_detail"]
        out.append(f"- LENIENT never stopped early on seeds: {seeds(d['never_stopped_early'])}; largest distance difference between the rules on them: {d['never_stopped_early_max_dist_diff']:g}")
        out.append(f"- steps compared for the shared path: {d['shared_path_steps']}")
        fp = r["lenient_passed_check_but_failed_judgement"]
        out.append("- passed CEM's check but failed the judgement (LENIENT): " + (", ".join(f"seed {s} round {a} step {b}" for s, a, b in fp) or "none"))
        out.append(f"- PLAN_WM_CHUNK: LENIENT {'/'.join(r['wm_chunks']['lenient'])}, STRICT {'/'.join(r['wm_chunks']['strict'])} (None = not recorded)")
        out.append("")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", nargs=3, action="append", required=True, metavar=("NAME", "LENIENT_DIR", "STRICT_DIR"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res, rows = [], []
    for name, ld, sd in args.pair:
        L, S = load_run(Path(ld), "LENIENT"), load_run(Path(sd), "STRICT")
        res.append(compare(name, L, S))
        for s in res[-1]["seeds"]:
            a, b = L[s], S[s]
            rows.append({"model": name, "seed": s, "lenient_success": int(a["success"]), "strict_success": int(b["success"]),
                         **{f"strict_success_after_round{r}": int(bool(b["solved_round"]) and b["solved_round"] <= r) for r in range(1, MAX_ROUNDS + 1)},
                         "lenient_stop_round": a["solved_round"], "lenient_stop_step": a["stop_step"],
                         "lenient_final_dist": a["dist"], "strict_final_dist": b["dist"],
                         "lenient_cem_steps": a["cem_steps"], "strict_cem_steps": b["cem_steps"], "lenient_wall_s": a["wall"], "strict_wall_s": b["wall"],
                         "lenient_wm_chunk": a["chunk"], "strict_wm_chunk": b["chunk"]})
    with open(out / "episodes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    (out / "summary.json").write_text(json.dumps(res, indent=1) + "\n")
    text = markdown(res)
    (out / "summary.md").write_text(text + "\n")
    print(text)
    bad = [(r["model"], k) for r in res for k, v in r["checks"].items() if v is False]
    if bad:
        raise SystemExit(f"FAILED CHECKS: {bad}")


if __name__ == "__main__":
    main()
