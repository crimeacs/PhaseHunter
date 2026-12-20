import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "benchmark"))
from timing import advantage, aic_pick, bandpass, choose_families, choose_pairs, family_reference, match


def wavelets(delays, n=1200, noise=0.0, seed=0):
    """One random wavelet train per row, its onset at 500 + delay samples (fractional delays by phase shift)."""
    g = torch.Generator().manual_seed(seed)
    t = torch.arange(n).float()
    pulse = torch.randn(len(delays), 1, 400, generator=g) * torch.exp(-torch.arange(400) / 80.0)
    base = torch.zeros(len(delays), 1, n)
    base[..., 500:900] = pulse
    f = torch.fft.rfftfreq(n)
    moved = torch.fft.irfft(torch.fft.rfft(base) * torch.exp(-2j * torch.pi * f * delays[:, None, None]), n)
    extra = noise * torch.randn(2, len(delays), 1, n, generator=g)
    assert len(t) == n
    return base + extra[0], moved + extra[1]


def test_match_finds_a_fractional_delay_whatever_the_centres():
    true = torch.tensor([0.0, 3.4, -27.25, 60.6])
    a, b = (bandpass(x, 1, 20) for x in wavelets(true, noise=0.02))
    length = torch.full((4,), 200)
    for jitter in (0, 25, -20):
        delay, cc, margin = match(a, b, torch.full((4,), 500 + jitter), torch.full((4,), 490 - jitter), 80, length)
        assert (delay - true).abs().max() < 0.3
        assert cc.min() > 0.95 and margin.min() > 0.1


def test_match_scores_unrelated_waveforms_low():
    a, _ = wavelets(torch.zeros(50), seed=1)
    _, b = wavelets(torch.zeros(50), seed=2)
    _, cc, _ = match(bandpass(a, 1, 20), bandpass(b, 1, 20), torch.full((50,), 500), torch.full((50,), 500), 50,
                     torch.full((50,), 200))  # fmt: skip
    assert (cc > 0.9).float().mean() == 0


def test_a_periodic_signal_has_a_rival_peak():
    x = torch.sin(torch.arange(1200) * 2 * torch.pi / 20)[None, None]
    _, _, margin = match(x, x, torch.tensor([500]), torch.tensor([500]), 50, torch.tensor([200]))
    assert margin.item() < 0.05


def test_aic_finds_a_clean_onset():
    x = 0.01 * torch.randn(20, 1200, generator=torch.Generator().manual_seed(0))
    x[:, 500:] += torch.randn(20, 700, generator=torch.Generator().manual_seed(1))
    assert (aic_pick(x, torch.full((20,), 380)) - 500).abs().max() <= 2


def test_pairs_share_a_station_not_an_event_and_respect_the_caps():
    rng = np.random.default_rng(0)
    xyz, station, event = rng.uniform(0, 3, (600, 3)), rng.integers(0, 4, 600), rng.integers(0, 200, 600)
    pairs = choose_pairs(xyz, station, event, rng, per_station=30, per_event=5)
    i, j = pairs.T
    assert len(pairs) > 50 and (station[i] == station[j]).all() and (event[i] != event[j]).all()
    assert np.linalg.norm(xyz[i] - xyz[j], axis=1).max() <= 1
    assert np.bincount(station[i]).max() <= 30 and np.bincount(np.r_[event[i], event[j]]).max() <= 5


def test_advantage_sign_and_interval():
    rng = np.random.default_rng(0)
    cell = rng.integers(0, 50, 5000)
    gain, low, high = advantage(rng.normal(0, 0.1, 5000), rng.normal(0, 0.05, 5000), cell)
    assert low > 0 and low < gain < high
    _, low, high = advantage(rng.normal(0, 0.1, 5000), rng.normal(0, 0.1, 5000), cell)
    assert low < 0 < high


def test_family_reference_leaves_the_record_out_and_exposes_a_constant_offset():
    rng = np.random.default_rng(0)
    truth = rng.uniform(1000, 2000, 60)
    analyst = truth + rng.normal(0, 3, 60)
    analyst[5] += 400  # one gross mistake
    hub, member = np.repeat([0, 30], 29), np.r_[1:30, 31:60]
    record, reference, _ = family_reference(hub, member, truth[member] - truth[hub], analyst)
    assert sorted(record) == list(range(60))
    assert np.abs(reference - truth[record]).max() < 3  # the mistake neither enters its own reference nor moves others
    late = truth + 20  # perfectly consistent and always 0.2 s late: invisible to pairs, plain here
    assert np.allclose(late[member] - late[hub], truth[member] - truth[hub])
    assert 18 < np.median(late[record] - reference) < 22


def test_families_are_big_enough_and_share_no_record():
    rng = np.random.default_rng(0)
    xyz, station, event = rng.uniform(0, 1, (900, 3)), rng.integers(0, 3, 900), np.arange(900)
    pairs = choose_families(xyz, station, event, rng, per_station=3)
    hub, count = np.unique(pairs[:, 0], return_counts=True)
    assert len(hub) >= 3 and count.min() >= 11
    assert len(np.unique(np.r_[hub, pairs[:, 1]])) == len(hub) + len(pairs)
    assert (station[pairs[:, 0]] == station[pairs[:, 1]]).all()
