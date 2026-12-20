import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from phasehunter.calibration import calibration_scores

spec = importlib.util.spec_from_file_location("verdict", Path(__file__).parents[1] / "benchmark" / "verdict.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
RUNS = ["a", "b"]


def results(mae=0.05, cover=0.68, crps=0.03, rejected=0.97):
    compare, tasks = [], []
    for dataset in ("STEAD", "ETHZ"):
        for model in (*RUNS, "PhaseNet", "EQTransformer"):
            ours = model in RUNS
            m = mae if ours else 0.1
            for phase in "PS":
                calibrated = dict(mae=m, mse=(2 * m) ** 2, cover68=cover, cover95=0.95, crps=crps if ours else 0.06)
                compare.append(
                    dict(dataset=dataset, phase=phase, model=model, peak=dict(mae=m, rmse=2 * m), calibrated=calibrated)
                )
            moved = {"1.5": dict(mae=m), "27": dict(mae=m)}
            tasks.append(dict(dataset=dataset, model=model, moved=moved, events_kept=0.95, noise_rejected=rejected))
    return compare, tasks


def passed(goals):
    return [all(c[1] is True for c in goals[f"goal{i}"]) for i in range(1, 5)]


def test_a_good_model_passes_and_each_fault_fails_its_own_goal():
    assert passed(module.verdict(*results(), RUNS)) == [True] * 4
    assert passed(module.verdict(*results(cover=0.60), RUNS)) == [False, True, True, True]
    assert passed(module.verdict(*results(mae=0.12), RUNS)) == [True, False, True, True]
    assert passed(module.verdict(*results(rejected=0.90), RUNS)) == [True, True, False, True]
    assert passed(module.verdict(*results(crps=0.07), RUNS)) == [True, True, True, False]


def test_a_win_must_exceed_the_spread_between_seeds():
    assert module.contest([0.05, 0.06], 0.08) == "win"
    assert module.contest([0.05, 0.06], 0.065) == "tie"
    assert module.contest([0.05, 0.06], 0.055) == "tie"
    assert module.contest([0.09, 0.10], 0.07) == "loss"


def test_the_published_number_counts_when_it_is_the_stronger_one():
    goals = module.verdict(*results(mae=0.08), RUNS)
    assert {c[0]: c[1] for c in goals["goal5"]}["STEAD P MAE"] == "loss"  # 0.07 was published
    assert {c[0]: c[1] for c in goals["goal5"]}["ETHZ P MAE"] == "win"


def test_squared_error_of_the_median():
    p = torch.zeros(2, 1000)
    p[0, 500] = p[1, 300] = 1
    scores = calibration_scores(p, torch.tensor([510.0, 340.0]))
    assert np.sqrt(scores["mse"]) == pytest.approx(np.sqrt((0.1**2 + 0.4**2) / 2), abs=0.006)
