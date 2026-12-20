"""Pass or fail on the goals set before training. Written on 2026-12-19, before any test score of the new model.

    python benchmark/verdict.py compare_test_final.json tasks_test_final.json --runs all-s0,all-s1,all-s2

Our pick is the median of the calibrated distribution. The opponent gets the best of three: the number published
by Muenchmeyer et al. (2022, tables for task 3, best of six models), and PhaseNet's and EQTransformer's
downloadable weights on the same windows, both as normally used (the peak) and after our calibration.

Added on 2026-12-20, before any score of SeisT was seen: every other model in the table is an opponent under the same
rule, so SeisT gets the best of its three sizes, as normally used or after our calibration.
"""

from __future__ import annotations

import argparse
import json
import math

# best published MAE and RMSE in seconds over the six models of the benchmark paper
PUBLISHED = {
    ("STEAD", "P"): (0.07, 0.19),
    ("STEAD", "S"): (0.10, 0.23),
    ("ETHZ", "P"): (0.11, 0.35),
    ("ETHZ", "S"): (0.15, 0.49),
    ("InstanceCountsCombined", "P"): (0.23, 0.73),
    ("InstanceCountsCombined", "S"): (0.23, 0.63),
    ("GEOFON", "P"): (0.42, 0.96),
    ("GEOFON", "S"): (0.71, 1.28),
}
GOAL_SETS = ("STEAD", "ETHZ")  # the two datasets named in goals 1 to 4


def contest(ours: list[float], opponent: float) -> str:
    """ "win" if even the worst seed is better by more than the spread between seeds, "loss" if even the best
    seed is worse by more than that, otherwise "tie"."""
    spread = max(ours) - min(ours)
    if opponent - max(ours) > spread:
        return "win"
    return "loss" if min(ours) - opponent > spread else "tie"


def rmse(row: dict) -> float:
    return math.sqrt(row["calibrated"]["mse"])


def verdict(compare: list[dict], tasks: list[dict], runs: list[str], goal_sets=GOAL_SETS) -> dict:
    cell = {(r["dataset"], r["phase"], r["model"]): r for r in compare}
    task = {(r["dataset"], r["model"]): r for r in tasks}
    goals: dict[str, list] = {f"goal{i}": [] for i in range(1, 6)}
    for dataset in goal_sets:
        for phase in "PS":
            net = cell[dataset, phase, "PhaseNet"]
            for run in runs:
                c, where = cell[dataset, phase, run]["calibrated"], f"{dataset} {phase} {run}"
                inside = 0.65 <= c["cover68"] <= 0.71 and 0.93 <= c["cover95"] <= 0.97
                goals["goal1"].append((where, inside, f"68%: {c['cover68']:.3f}, 95%: {c['cover95']:.3f}"))
                theirs = min(net["peak"]["mae"], net["calibrated"]["mae"])
                goals["goal2"].append((where, c["mae"] <= 1.1 * theirs, f"MAE {c['mae']:.3f} against {theirs:.3f} s"))
                theirs = net["calibrated"]["crps"]
                goals["goal4"].append((where, c["crps"] < theirs, f"CRPS {c['crps']:.4f} against {theirs:.4f}"))
        for run in runs:
            ours, net = task[dataset, run], task[dataset, "PhaseNet"]
            for place, score in ours["moved"].items():
                theirs = net["moved"][place]["mae"]
                text = f"P MAE {score['mae']:.3f} against {theirs:.3f} s"
                goals["goal2"].append((f"{dataset} onset at {place} s {run}", score["mae"] <= 1.1 * theirs, text))
            kept, rejected = ours["events_kept"], ours["noise_rejected"]
            if rejected is not None:
                text = f"noise rejected {rejected:.3f}, earthquakes kept {kept:.3f}"
                # the threshold comes from validation data, so the share kept on test can only be near 95%
                goals["goal3"].append((f"{dataset} {run}", rejected >= 0.95 and kept >= 0.94, text))
    for dataset, phase in sorted({(d, p) for d, p, _ in cell}):
        others = [r for (d, p, m), r in cell.items() if (d, p) == (dataset, phase) and m not in runs]
        mine = [cell[dataset, phase, r] for r in runs]
        mae, root = PUBLISHED.get((dataset, phase), (math.inf, math.inf))
        rows = {
            "MAE": (
                [r["calibrated"]["mae"] for r in mine],
                min([mae] + [min(r["peak"]["mae"], r["calibrated"]["mae"]) for r in others]),
            ),
            "RMSE": ([rmse(r) for r in mine], min([root] + [min(r["peak"]["rmse"], rmse(r)) for r in others])),
        }
        for name, (ours, opponent) in rows.items():
            text = f"{min(ours):.3f} to {max(ours):.3f} against {opponent:.3f} s"
            goals["goal5"].append((f"{dataset} {phase} {name}", contest(ours, opponent), text))
    return goals


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("compare")
    parser.add_argument("tasks")
    parser.add_argument("--runs", required=True)
    parser.add_argument("--goal-sets", default=",".join(GOAL_SETS), help="change only to try the script out")
    args = parser.parse_args()
    goals = verdict(
        json.load(open(args.compare)), json.load(open(args.tasks)), args.runs.split(","), args.goal_sets.split(",")
    )
    for name, checks in goals.items():
        if name == "goal5":
            counts = {k: sum(c[1] == k for c in checks) for k in ("win", "tie", "loss")}
            print(f"{name}: {counts}")
        else:
            print(
                f"{name}: {'PASS' if checks and all(c[1] for c in checks) else 'FAIL'} ({sum(c[1] for c in checks)} of {len(checks)})"
            )
        for where, result, text in checks:
            print(f"   {str(result):5} {where}: {text}")


if __name__ == "__main__":
    main()
