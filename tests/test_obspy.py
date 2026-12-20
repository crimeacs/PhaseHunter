import numpy as np
import pytest
import torch

from phasehunter import PhaseHunterNet, load, pick_stream

from .test_stream import SpikeNet

obspy = pytest.importorskip("obspy")
START = obspy.UTCDateTime("2019-07-04T17:33:49")


def trace(channel, data, rate=100.0, start=START, station="CLC"):
    header = {"network": "CI", "station": station, "channel": channel, "sampling_rate": rate, "starttime": start}
    return obspy.Trace(np.asarray(data, dtype=np.float32), header)


def spike(at, samples=6000):
    x = np.zeros(samples)
    x[at] = 1
    return x


def test_components_in_any_order_and_numbered_horizontals():
    stream = obspy.Stream([trace("HH2", spike(50) * 0), trace("HH1", spike(2500)), trace("HHZ", spike(1000))])
    picks = pick_stream(SpikeNet(), stream)
    assert [(p["phase"], round(p["time"] - START, 2)) for p in picks] == [("P", 10.0), ("S", 25.0)]


def test_vertical_only_and_two_stations():
    stream = obspy.Stream([trace("HHZ", spike(1000)), trace("BHZ", spike(3000), station="SRT")])
    picks = pick_stream(SpikeNet(), stream)
    assert [(p["station"], round(p["time"] - START, 2)) for p in picks] == [("CLC", 10.0), ("SRT", 30.0)]


def test_late_channel_and_gap_keep_the_clock():
    late = trace("HHZ", spike(1000, 3000), start=START + 60)
    stream = obspy.Stream([trace("HHZ", spike(500, 3000)), late, trace("HHN", np.zeros(9000))])
    assert [round(p["time"] - START, 2) for p in pick_stream(SpikeNet(), stream)] == [5.0, 70.0]


def test_resampling_keeps_the_onset_time():
    rate, x = 200.0, np.zeros(12000)
    x[4000:4005] = [0.6, 1.8, 3.0, 1.8, 0.6]
    picks = pick_stream(SpikeNet(), obspy.Stream([trace("HHZ", x, rate=rate)]))
    assert len(picks) == 1 and picks[0]["time"] - START == pytest.approx(20.01, abs=0.02)


def test_checkpoint_round_trip(tmp_path):
    torch.manual_seed(0)
    net = PhaseHunterNet(widths=(8, 12, 16, 24, 32), depth=1, attention=1).eval()
    torch.save({"model": net.state_dict(), "config": net.config}, tmp_path / "net.pt")
    x = torch.randn(1, 3, 3000)
    assert torch.equal(load(tmp_path / "net.pt")(x), net(x))
    values = {"temperature": 0.8, "sigma": 2.0, "miss": 0.01, "reach": {0.68: 0.6}}
    torch.save({"model": net.state_dict(), "config": net.config, "calibration": {"P": values}}, tmp_path / "c.pt")
    assert load(tmp_path / "net.pt").calibration == {}
    assert load(tmp_path / "c.pt").calibration["P"].reach == {0.68: 0.6}
