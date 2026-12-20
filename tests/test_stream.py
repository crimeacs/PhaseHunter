import hashlib
from pathlib import Path

import numpy as np
import pytest
import torch

from phasehunter import stream
from phasehunter.calibration import Calibrator
from phasehunter.net import PhaseHunterNet
from phasehunter.stream import _window_picks, load, onset_curves, pick_array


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


def curves(centres, width):
    """Log-probability curves over a 30 s window."""
    return -0.5 * ((np.arange(3000) - np.asarray(centres)[:, None]) / width) ** 2


def test_the_interval_a_user_gets_holds_the_truth_as_often_as_it_says():
    rng = np.random.default_rng(0)
    near = 300 + 400 * rng.random(2000)  # calibration picks, 10 s windows; the picker is 5 times too sure
    calibrator = Calibrator.fit(
        torch.from_numpy(curves(near + 15 * rng.normal(size=2000), 3)[:, :1000]).float(), torch.from_numpy(near).float()
    )
    truth = rng.uniform(100, 2900, 500)
    held = {True: 0, False: 0}
    for true, log_p in zip(truth, curves(truth + 15 * rng.normal(size=500), 3)):
        p = np.exp(log_p)
        for fitted in held:
            found = _window_picks(p / p.sum(), 0.5, 50, 100.0, calibrator=calibrator if fitted else None)
            held[fitted] += found[0][2] <= true / 100 <= found[0][3]
    assert held[False] / 500 < 0.3
    assert held[True] / 500 == pytest.approx(0.68, abs=0.06)


def test_a_second_onset_nearby_does_not_widen_the_first():
    calibrator = Calibrator(1.0, 5.0, 0.001, {0.68: 0.68})
    one, two = np.zeros(3000), np.zeros(3000)
    one[1000], two[1000], two[1300] = 1, 0.5, 0.5
    alone = _window_picks(one, 0.4, 50, 100.0, calibrator=calibrator)
    pair = _window_picks(two, 0.4, 50, 100.0, calibrator=calibrator)
    assert len(pair) == 2 and sorted(round(q[0]) for q in pair) == [10, 13]
    assert all(q[1] == pytest.approx(alone[0][1], rel=0.05) for q in pair)


def test_curves_are_whole_and_skip_gaps():
    x = record(12000, p=[500, 9000], s=[700])
    x[:, 3000:8000] = 0
    starts, logp = onset_curves(SpikeNet(), x)
    assert logp.shape == (len(starts), 2, 3001)
    assert np.allclose(np.exp(logp).sum(-1), 1, atol=1e-4)
    assert 40.0 not in starts and starts[0] == 0 and starts[-1] == 90
    assert logp[0, 0, :-1].argmax() == 500 and logp[0, 1, :-1].argmax() == 700
    assert logp[-1, 1].argmax() == 3000  # no S in the last window


def test_curves_of_an_empty_record():
    starts, logp = onset_curves(SpikeNet(), np.zeros((3, 4000)))
    assert len(starts) == 0 and logp.shape == (0, 2, 3001)


def test_load_without_a_path_downloads_once_and_checks_the_hash(tmp_path, monkeypatch):
    net = PhaseHunterNet()
    raw = tmp_path / "raw.pt"
    torch.save(dict(model=net.state_dict(), config=net.config, calibration={"P": {"sigma": 2.0}}), raw)
    published = Path(stream.WEIGHTS).name  # PyTorch reads the hash from the name, so test the real pattern
    digest = published.rsplit("-", 1)[1].removesuffix(".pt")
    good = tmp_path / published.replace(digest, hashlib.sha256(raw.read_bytes()).hexdigest()[: len(digest)])
    bad = tmp_path / published
    for copy in (good, bad):
        copy.write_bytes(raw.read_bytes())
    monkeypatch.setenv("TORCH_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(stream, "WEIGHTS", good.as_uri())
    assert load().calibration["P"].sigma == 2.0
    good.unlink()
    assert load().calibration["P"].sigma == 2.0  # from the cache
    monkeypatch.setattr(stream, "WEIGHTS", bad.as_uri())
    with pytest.raises(RuntimeError, match="hash"):
        load()
