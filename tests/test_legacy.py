"""The 2023 model: one test for each bug that was repaired."""

import numpy as np
import pytest
import torch

from phasehunter.dataloader import Augmentations

CROP, PADDING = 3000, 120


@pytest.fixture
def augmentations():
    torch.manual_seed(0)
    return Augmentations(padding=PADDING, crop_length=CROP, fs=100, lowcut=0.2, highcut=40, order=4)


@pytest.mark.parametrize("onset", [400, 700, 1500, 4500])
@pytest.mark.parametrize("length", [6000, 9000])
def test_training_onsets_cover_the_whole_window(augmentations, onset, length):
    sample = np.zeros((3, length))
    positions = np.array([float(augmentations.shuffle(sample, onset, onset, False)[2]) for _ in range(2000)])
    assert positions.min() >= PADDING and positions.max() <= CROP - PADDING
    assert np.histogram(positions, bins=4, range=(0, CROP))[0].min() > 350


@pytest.mark.parametrize("onset", [60, 200, 2999, 4500, 8900])
@pytest.mark.parametrize("test", [False, True])
def test_the_onset_is_where_the_label_says(augmentations, onset, test):
    sample = np.zeros((3, 9000))
    sample[:, onset] = 1
    for _ in range(50):
        start, end, p, s = augmentations.shuffle(sample, onset, onset + 300, test)
        window = augmentations.cut(sample, start, end)
        assert window.shape == (3, CROP) and s == p + 300
        assert window[0].argmax() == p and window.sum() == 3


def test_test_mode_puts_a_late_onset_after_the_padding(augmentations):
    assert augmentations.shuffle(np.zeros((3, 9000)), 4500, 5000, True)[2] == PADDING


def test_the_random_band_changes_the_filter(augmentations):
    noise = np.random.default_rng(0).normal(size=(3, CROP))
    low = augmentations.butter_bandpass_filter(noise, 0.5, 10, 100, 4)
    high = augmentations.butter_bandpass_filter(noise, 0.5, 45, 100, 4)
    assert low.std() < 0.7 * high.std()
    assert np.abs(augmentations.butter_bandpass_filter(noise, 0.001, 49, 100, 4)).max() < 20


def test_rotation_turns_the_horizontals_and_keeps_their_energy(augmentations):
    wave = np.random.default_rng(0).normal(size=(3, 500))
    turned = augmentations.rotate_waveform(wave, 90)
    np.testing.assert_allclose(turned[0], wave[0])
    np.testing.assert_allclose(turned[1], -wave[2], atol=1e-9)
    np.testing.assert_allclose(turned[2], wave[1], atol=1e-9)


def test_continuous_picking_removes_each_components_own_mean():
    pytest.importorskip("masksembles")
    pytest.importorskip("lightning")
    obspy = pytest.importorskip("obspy")
    from phasehunter.model import PhaseHunter

    seen = []

    class Spy(PhaseHunter):
        def forward(self, x):
            seen.append(x.cpu())
            return torch.rand(128, 2), torch.zeros(128, 4)

    rng, stream = np.random.default_rng(0), obspy.Stream()
    for channel, offset in (("HHZ", 1000.0), ("HHN", -500.0), ("HHE", 0.0)):
        data = rng.normal(size=6001) + offset
        data[3000:] = 0  # the second half minute is a gap
        stream += obspy.Trace(data, {"channel": channel, "sampling_rate": 100.0})
    found = Spy().process_continuous_waveform(stream)
    assert len(found) == 1 and len(seen) == 1
    assert seen[0].mean(-1).abs().max() < 1e-3 and seen[0].abs().max() == 1
