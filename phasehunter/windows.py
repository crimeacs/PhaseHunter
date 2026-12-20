"""Training windows and GPU augmentations.

Each prepared dataset is a folder of shards (float16, time x ZNE, 100 Hz) and an index with the arrivals.
A training window is cut so that the chosen arrival lands anywhere in it with equal probability.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

MAX_ONSETS = 4


def label_window(arrivals, start: int, stop: int, noise: bool):
    """Onsets inside [start, stop) and which of the two phases have a usable label.

    "No onset" may only be claimed when it is known. If a phase was never labelled on this trace it is
    unknown, unless the window ends before every labelled arrival (nothing has arrived yet).
    """
    onsets = np.full((2, MAX_ONSETS), np.nan, dtype=np.float32)
    known = np.zeros(2, dtype=bool)
    first = min((a[0] for a in arrivals), default=None)
    for k, phase in enumerate("PS"):
        times = [a[0] for a in arrivals if a[1] == phase]
        inside = [t - start for t in times if start <= t < stop][:MAX_ONSETS]
        onsets[k, : len(inside)] = inside
        known[k] = noise or bool(times) or (first is not None and stop <= first)
    return onsets, known


def place_window(samples: int, length: int, anchor: float | None, rng, margin: int = 25, inside: bool = True) -> int:
    """Start of a window that holds `anchor` at a uniformly random place.

    With `inside` the window stays within the trace if it fits. That ties the place of the onset to the record:
    if P comes 7 s after the record starts, it is never seen later than 7 s into a window.
    """
    if anchor is None:
        low, high = 0, max(samples - length, 0)
    else:
        low, high = int(anchor) - length + margin, int(anchor) - margin
        if samples >= length and inside:
            low, high = max(low, 0), min(high, samples - length)
            if high < low:
                low = high = int(np.clip(int(anchor) - length // 2, 0, samples - length))
    return int(rng.integers(low, high + 1))


def cut(wave: np.ndarray, start: int, length: int) -> np.ndarray:
    """Window as (3, length) float32, zero-filled where the trace does not reach."""
    out = np.zeros((3, length), dtype=np.float32)
    a, b = max(start, 0), min(start + length, len(wave))
    if b > a:
        part = np.asarray(wave[a:b], dtype=np.float32)
        out[:, a - start : b - start] = (part - part.mean(0)).T
    return out


class Prepared:
    """One dataset split, memory-mapped. `exclude` names traces to leave out."""

    def __init__(self, folder: str | Path, split: str | None, exclude=()):
        self.folder = Path(folder)
        index = pd.read_parquet(self.folder / "index.parquet")
        # pick-benchmark numbers traces by their place among the dev and test traces, in dataset order
        judged = index["split"].isin(["dev", "test"])
        index["target_idx"] = (judged.cumsum() - 1).where(judged, -1)
        if split is not None:
            index = index[index["split"] == split]
        if len(exclude):
            index = index[~index["trace_name"].astype(str).isin(set(exclude))]
        index = index.reset_index(drop=True)
        self.shard = index["shard"].to_numpy()
        self.offset = index["offset"].to_numpy()
        self.samples = index["samples"].to_numpy()
        self.noise = (index["category"].fillna("").astype(str).str.lower() == "noise").to_numpy()
        self.index = index
        self.arrivals = [json.loads(a) for a in index["arrivals"]]
        self._maps: dict[int, np.ndarray] = {}

    def __len__(self):
        return len(self.shard)

    def wave(self, i: int) -> np.ndarray:
        shard = int(self.shard[i])
        if shard not in self._maps:
            self._maps[shard] = np.load(self.folder / f"{shard:04d}.npy", mmap_mode="r")
        return self._maps[shard][self.offset[i] : self.offset[i] + self.samples[i]]


class TrainingWindows(Dataset):
    """Endless mixture of datasets. `weights` are sampling probabilities per dataset."""

    def __init__(
        self,
        datasets,
        weights,
        length: int = 3000,
        size: int = 1_000_000,
        noise_share: float = 0.12,
        free_share: float = 0.3,
    ):
        self.datasets, self.length, self.size, self.noise_share = datasets, length, size, noise_share
        self.weights = np.asarray(weights, dtype=float) / np.sum(weights)
        self.free_share = free_share  # windows that may start before the record or end after it, zero-filled there
        self.events = [np.flatnonzero([bool(a) for a in d.arrivals]) for d in datasets]
        self.noises = [np.flatnonzero([not a and n for a, n in zip(d.arrivals, d.noise)]) for d in datasets]
        self.epoch = 0

    def __len__(self):
        return self.size

    def __getitem__(self, item):
        rng = np.random.default_rng((self.epoch, item))
        which = int(rng.choice(len(self.datasets), p=self.weights))
        data = self.datasets[which]
        quiet = rng.random() < self.noise_share
        use_noise = quiet and len(self.noises[which]) > 0
        row = int(rng.choice(self.noises[which] if use_noise else self.events[which]))
        arrivals, samples = data.arrivals[row], int(data.samples[row])
        anchor = None
        if arrivals and rng.random() < 0.95:  # the other 5% are cut anywhere in the trace
            anchor = arrivals[int(rng.integers(len(arrivals)))][0]
        start = place_window(samples, self.length, anchor, rng, inside=rng.random() >= self.free_share)
        if quiet and arrivals:
            # no noise recordings in this dataset: use the stretch before the first arrival if it is long enough
            room = int(min(a[0] for a in arrivals)) - 50 - self.length
            if room >= 0:
                start = int(rng.integers(0, room + 1))
        onsets, known = label_window(arrivals, start, start + self.length, bool(use_noise))
        return (
            torch.from_numpy(cut(data.wave(row), start, self.length)),
            torch.from_numpy(onsets),
            torch.from_numpy(known),
        )


def augment(x: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    """Changes a batch (n, 3, samples) in ways that leave the arrival times where they are."""
    n = len(x)
    u = lambda *shape: torch.rand(*shape, device=x.device, generator=generator)
    x = x / x.std(-1, keepdim=True).amax(1, keepdim=True).clamp_min(1e-10)
    x = x * torch.where(u(n, 1, 1) < 0.5, -1.0, 1.0)
    # rotate the two horizontals about the vertical
    angle = 2 * torch.pi * u(n, 1) * (u(n, 1) < 0.5)
    north, east = x[:, 1], x[:, 2]
    x = torch.stack((x[:, 0], north * angle.cos() - east * angle.sin(), north * angle.sin() + east * angle.cos()), 1)
    # white or low-frequency-weighted noise, up to half the window's standard deviation
    noise = torch.randn(x.shape, device=x.device, generator=generator)
    smooth = torch.nn.functional.avg_pool1d(noise, 9, stride=1, padding=4) * 3.0
    noise = torch.where(u(n, 1, 1) < 0.5, noise, smooth)
    x = x + noise * 0.5 * u(n, 1, 1) ** 3 * (u(n, 1, 1) < 0.4)
    # missing components: lose both horizontals, or any single channel
    keep = torch.ones(n, 3, 1, device=x.device)
    draw = u(n)
    keep[draw < 0.08, 1:] = 0
    single = (draw >= 0.08) & (draw < 0.14)
    keep[single, torch.randint(0, 3, (n,), device=x.device, generator=generator)[single]] = 0
    return x * keep
