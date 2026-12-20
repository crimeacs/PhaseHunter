import json

import numpy as np
import pandas as pd
import pytest
import torch

from phasehunter.windows import Prepared, TrainingWindows, augment, cut, label_window, place_window


def test_onset_position_is_uniform_over_the_window():
    """The 2023 crops put every onset in the first third of the window."""
    rng = np.random.default_rng(0)
    place = np.array([4000 - place_window(9000, 3000, 4000, rng) for _ in range(5000)]) / 3000
    assert np.allclose(np.percentile(place, [10, 50, 90]), [0.1, 0.5, 0.9], atol=0.03)


def test_window_stays_inside_the_trace_when_it_fits():
    rng = np.random.default_rng(0)
    starts = [place_window(6000, 3000, 5900, rng) for _ in range(500)]
    assert min(starts) >= 0 and max(starts) <= 3000
    assert all(s <= 5900 < s + 3000 for s in starts)


def test_unpicked_phase_is_unknown_not_absent():
    onsets, known = label_window([(1000.0, "P", "P")], 500, 3500, noise=False)
    assert onsets[0, 0] == 500 and known.tolist() == [True, False]
    _, before = label_window([(5000.0, "P", "P")], 500, 3500, noise=False)
    assert before.tolist() == [True, True]
    _, noise = label_window([], 0, 3000, noise=True)
    assert noise.tolist() == [True, True]


def test_cut_aligns_samples_with_labels():
    wave = np.zeros((2000, 3), dtype=np.float16)
    wave[700] = 1
    assert cut(wave, 300, 1000)[0].argmax() == 400
    assert cut(wave, -100, 1000)[0].argmax() == 800


def test_augmentations_keep_the_onset_in_place():
    torch.manual_seed(0)
    x = 1e-3 * torch.randn(64, 3, 1000)
    x[..., 600:] += torch.randn(64, 3, 400)
    y = augment(x)
    assert torch.isfinite(y).all()
    energy = y.square().sum(1)
    assert (energy[:, 600:].mean(-1) > 1.5 * energy[:, :600].mean(-1)).float().mean() > 0.95


@pytest.fixture
def folder(tmp_path):
    rng, rows, waves, offset = np.random.default_rng(0), [], [], 0
    for i in range(20):
        n, p = 4000 + 100 * i, 1500 + 50 * i
        wave = 1e-3 * rng.standard_normal((n, 3))
        wave[p] = 1
        noise = i % 4 == 0
        arrivals = [] if noise else [(float(p), "P", "P")]
        rows.append(
            dict(
                shard=0,
                offset=offset,
                samples=n,
                split="train",
                category="noise" if noise else "",
                arrivals=json.dumps(arrivals),
            )
        )
        waves.append(wave.astype(np.float16))
        offset += n
    np.save(tmp_path / "0000.npy", np.concatenate(waves))
    pd.DataFrame(rows).to_parquet(tmp_path / "index.parquet")
    return tmp_path


def test_training_window_label_points_at_the_spike(folder):
    data = TrainingWindows([Prepared(folder, "train")], [1], size=200)
    seen = 0
    for i in range(200):
        x, onsets, _ = data[i]
        assert x.shape == (3, 3000)
        if torch.isfinite(onsets[0, 0]):
            seen += 1
            assert int(x[0].argmax()) == int(onsets[0, 0])
    assert seen > 100


def test_datasets_without_noise_learn_silence_from_before_the_first_arrival(tmp_path):
    wave = np.zeros((9000, 3), dtype=np.float16)
    wave[6000:] = 1
    row = {"shard": 0, "offset": 0, "samples": 9000, "split": "train", "category": ""}
    pd.DataFrame([row | {"arrivals": json.dumps([(6000.0, "P", "P")])}]).to_parquet(tmp_path / "index.parquet")
    np.save(tmp_path / "0000.npy", wave)
    data = TrainingWindows([Prepared(tmp_path, "train")], [1], size=200, noise_share=1.0)
    for i in range(200):
        x, onsets, known = data[i]
        assert x.abs().max() == 0 and torch.isnan(onsets).all() and known.all()


def test_excluded_traces_leave_training_but_keep_the_benchmark_numbering(tmp_path):
    names, splits = ["a", "b", "c", "d"], ["train", "dev", "train", "test"]
    rows = [
        {"shard": 0, "offset": 0, "samples": 10, "split": s, "category": "", "arrivals": "[]", "trace_name": n}
        for n, s in zip(names, splits, strict=True)
    ]
    pd.DataFrame(rows).to_parquet(tmp_path / "index.parquet")
    assert Prepared(tmp_path, "train", exclude=["a"]).index["trace_name"].tolist() == ["c"]
    everything = Prepared(tmp_path, None, exclude=["b"]).index
    assert everything["target_idx"].tolist() == [-1, -1, 1]


def test_an_early_onset_is_also_seen_late_in_the_window(tmp_path):
    wave = np.zeros((6000, 3), dtype=np.float16)
    wave[700] = 1
    row = {"shard": 0, "offset": 0, "samples": 6000, "split": "train", "category": "", "trace_name": "a"}
    pd.DataFrame([row | {"arrivals": json.dumps([(700.0, "P", "P")])}]).to_parquet(tmp_path / "index.parquet")
    np.save(tmp_path / "0000.npy", wave)
    data = TrainingWindows([Prepared(tmp_path, "train")], [1], size=600, noise_share=0.0)
    places = []
    for i in range(600):
        x, onsets, _ = data[i]
        if torch.isnan(onsets[0]).all():  # 5% of windows are cut anywhere in the record
            continue
        at = float(onsets[0][0])
        assert x[0].argmax() == round(at)
        places.append(at)
    assert len(places) > 540 and np.mean(np.array(places) > 1500) > 0.08
