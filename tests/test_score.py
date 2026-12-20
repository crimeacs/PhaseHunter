import numpy as np
import pandas as pd
import torch

from phasehunter.score import auc, context_start, match_targets, onset_scores, restrict, summarise


def test_context_never_depends_on_the_pick_and_stays_in_the_trace():
    assert context_start(4000, 5000, 9000, 3000) == 3000
    assert context_start(0, 1000, 9000, 3000) == 0
    assert context_start(8000, 9000, 9000, 3000) == 6000
    assert context_start(0, 1000, 2000, 3000) == 0


def test_restricting_removes_probability_outside_the_window():
    logp = torch.zeros(1, 2, 1000)
    logp[..., 900] = 50.0
    logp[..., 300] = 10.0
    out = summarise(restrict(logp.log_softmax(-1), torch.tensor([200]), torch.tensor([600])))
    assert out["median"].tolist() == [[300.0, 300.0]]


def test_intervals_of_a_gaussian():
    t = torch.arange(3000.0)
    out = summarise((-0.5 * ((t - 1000) / 50) ** 2).log_softmax(-1))
    assert abs(out["std"] - 50) < 0.5
    assert abs(out["hi68"] - out["lo68"] - 2 * 49.7) < 2
    assert abs(out["hi95"] - out["lo95"] - 2 * 98) < 2


def test_rmse_keeps_the_bias_as_the_benchmark_does():
    s = onset_scores(np.full(10, 0.3))
    assert np.isclose(s["rmse"], 0.3) and np.isclose(s["bias"], 0.3) and s["outliers"] == 0


def test_auc():
    assert auc(np.array([2, 3]), np.array([0, 1])) == 1
    assert auc(np.ones(4), np.ones(3)) == 0.5


def test_targets_with_repeated_names_go_to_the_right_trace():
    index = pd.DataFrame({"trace_name": ["a", "b", "a", "c"], "target_idx": [0, 1, 2, 3]})
    table = pd.DataFrame({"trace_name": ["a", "a", "b", "c", "zzz"], "trace_idx": [2, 0, 1, 3, 1]})
    assert match_targets(index, table).tolist() == [2, 0, 1, 3, -1]


def test_shifted_numbering_falls_back_to_unique_names_only():
    index = pd.DataFrame({"trace_name": ["a", "b", "a", "c"], "target_idx": [1, 2, 3, 4]})
    table = pd.DataFrame({"trace_name": ["a", "b", "c"], "trace_idx": [0, 1, 3]})
    assert match_targets(index, table).tolist() == [-1, 1, 3]


def test_a_name_shared_by_an_earthquake_and_a_noise_trace_is_settled_by_type():
    index = pd.DataFrame(
        {"trace_name": ["a", "b", "a"], "target_idx": [7, 8, 9], "category": [None, "earthquake", "noise"]}
    )
    picks = pd.DataFrame({"trace_name": ["a", "b"], "trace_idx": [0, 1]})
    assert match_targets(index, picks).tolist() == [0, 1]
    windows = pd.DataFrame({"trace_name": ["a", "a", "b"], "trace_idx": [0, 1, 2]})
    windows["trace_type"] = ["noise", "earthquake", "noise"]  # "b": a noise window cut from an earthquake trace
    assert match_targets(index, windows).tolist() == [2, 0, 1]
