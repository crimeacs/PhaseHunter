import numpy as np
import pytest
import torch

from phasehunter.stream import _window_picks, pick_array


class SpikeNet(torch.nn.Module):
    """Stands in for a trained model: P where the vertical spikes, S where the north component does."""

    rate = 100.0

    def __init__(self):
        super().__init__()
        self.unused = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x):
        onset = 25.0 * (x[:, :2] > 0.5).float()
        none = torch.full((*onset.shape[:2], 1), 12.0)
        return torch.cat((onset, none), -1).log_softmax(-1)


def record(samples, p=(), s=()):
    x = np.zeros((3, samples), dtype=np.float32)
    x[2] = 1e-3
    x[0, list(p)] = 1
    x[1, list(s)] = 1
    return x


def test_every_onset_is_found_once_whatever_its_place():
    p, s = [10, 2999, 7777, 11990], [1234, 9000]
    picks = pick_array(SpikeNet(), record(12000, p, s))
    assert [round(100 * q.time) for q in picks if q.phase == "P"] == p
    assert [round(100 * q.time) for q in picks if q.phase == "S"] == s


def test_quiet_record_and_gap_give_no_picks():
    assert pick_array(SpikeNet(), record(9000)) == []
    assert pick_array(SpikeNet(), np.zeros((3, 9000))) == []


def test_record_shorter_than_a_window():
    picks = pick_array(SpikeNet(), record(1500, [700]))
    assert len(picks) == 1 and picks[0].time == pytest.approx(7.0, abs=0.01)


def test_wrong_shape_is_refused():
    with pytest.raises(ValueError, match="shape"):
        pick_array(SpikeNet(), np.zeros((1, 3000)))


def test_two_onsets_in_one_window_are_separate_picks():
    p = np.zeros(3000)
    p[500], p[2000] = 0.6, 0.39
    found = _window_picks(p, 0.5, 50, 100.0)
    assert [round(f[0], 2) for f in found] == [5.0, 20.0]
    assert found[1][-1] > 0.6


def test_interval_matches_the_spread():
    t = np.arange(3000)
    p = np.exp(-0.5 * ((t - 1500) / 10) ** 2)
    time, std, low, high, probability = _window_picks(p / p.sum(), 0.5, 50, 100.0)[0]
    assert time == pytest.approx(15.0, abs=0.02) and std == pytest.approx(0.1, abs=0.005)
    assert (high - low) / 2 == pytest.approx(0.1, abs=0.01) and probability > 0.99


def test_onsets_closer_than_the_separation_are_one_pick():
    assert len(pick_array(SpikeNet(), record(9000, [4000, 4020]))) == 1
    assert len(pick_array(SpikeNet(), record(9000, [4000, 4100]))) == 2


def test_weak_side_lobe_is_not_a_second_pick():
    p = np.zeros(3000)
    p[500], p[2000] = 0.9, 0.08
    assert len(_window_picks(p, 0.5, 50, 100.0)) == 1


def test_probability_falls_when_the_network_doubts_there_is_an_onset():
    p = np.zeros(3000)
    p[500] = 0.6
    assert _window_picks(p, 0.5, 50, 100.0)[0][-1] == pytest.approx(0.6)
    assert _window_picks(p, 0.7, 50, 100.0) == []
