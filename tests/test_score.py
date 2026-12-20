import numpy as np
import torch

from phasehunter.score import auc, context_start, onset_scores, restrict, summarise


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
