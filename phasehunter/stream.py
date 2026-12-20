"""Picks on continuous three-component records of any length."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .net import PHASES, PhaseHunterNet


@dataclass(frozen=True)
class Pick:
    phase: str
    time: float  # seconds from the first sample
    std: float  # seconds
    low: float  # 68% interval, seconds from the first sample
    high: float
    probability: float  # that there is an onset of this phase here


def _window_picks(p: np.ndarray, threshold: float, half: int, rate: float, most: int = 8):
    """Split one window's onset probabilities (samples,) into separate picks.

    The network is trained to share its probability equally when a window holds several onsets of a phase,
    so the mass at one of them is compared with the strongest one plus the chance of no onset at all.
    """
    p, strongest, out = p.astype(np.float64).copy(), None, []
    none = max(1.0 - p.sum(), 0.0)
    for _ in range(most):
        centre = int(p.argmax())
        a, b = max(centre - half, 0), min(centre + half + 1, len(p))
        q = p[a:b].copy()
        mass = q.sum()
        strongest = mass if strongest is None else max(strongest, mass)
        probability = mass / max(strongest + none, 1e-9)
        if mass < 0.02 or probability < threshold:
            break
        q /= mass
        t = np.arange(a, b)
        mean = (q * t).sum()
        std = np.sqrt((q * (t - mean) ** 2).sum())
        cdf = q.cumsum()
        edges = []
        for level in (0.16, 0.5, 0.84):
            i = min(int(np.searchsorted(cdf, level)), len(q) - 1)
            edges.append(a + i + 0.5 - (cdf[i] - level) / q[i])  # each sample's mass is spread over the sample
        low, middle, high = edges
        out.append((middle / rate, std / rate, low / rate, high / rate, min(probability, 1.0)))
        p[a:b] = 0
    return out


def pick_array(
    net: PhaseHunterNet,
    data: np.ndarray,
    threshold: float = 0.5,
    window_s: float = 30.0,
    hop_s: float = 10.0,
    separation_s: float = 0.5,
    batch: int = 64,
) -> list[Pick]:
    """Pick a (3, samples) ZNE array sampled at the network's rate (100 Hz).

    Windows overlap, so every instant is read in several of them. Detections of one phase closer together
    than `separation_s` are one pick, and the most probable reading is kept.
    """
    data = np.asarray(data, dtype=np.float32)
    if data.ndim != 2 or data.shape[0] != 3:
        raise ValueError(f"expected an array of shape (3, samples), got {data.shape}")
    rate, length = net.rate, round(window_s * net.rate)
    total = data.shape[1]
    if total < length:
        data = np.pad(data, ((0, 0), (0, length - total)))
    last = data.shape[1] - length
    starts = sorted({*range(0, last + 1, round(hop_s * rate)), last})
    device = next(net.parameters()).device
    found: list[list[Pick]] = [[], []]
    net.eval()
    for i in range(0, len(starts), batch):
        some = starts[i : i + batch]
        x = torch.from_numpy(np.stack([data[:, s : s + length] for s in some])).to(device)
        alive = (x.abs().amax((1, 2)) > 0).cpu().numpy()  # a gap holds no picks
        with torch.no_grad():
            p = net(x)[..., :-1].exp().cpu().numpy()
        for start, window, ok in zip(some, p, alive):
            for k, phase in enumerate(PHASES if ok else ()):
                for t, std, low, high, prob in _window_picks(window[k], threshold, round(separation_s * rate), rate):
                    at = start / rate
                    if at + t <= total / rate:
                        found[k].append(Pick(phase, at + t, std, at + low, at + high, prob))
    kept: list[Pick] = []
    for picks in found:
        mine: list[Pick] = []
        for pick in sorted(picks, key=lambda q: -q.probability):
            if all(abs(pick.time - other.time) >= separation_s for other in mine):
                mine.append(pick)
        kept += mine
    return sorted(kept, key=lambda q: q.time)


def load(path, device: str = "cpu") -> PhaseHunterNet:
    """A trained network from a checkpoint file written by this repository."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    net = PhaseHunterNet(**saved["config"])
    net.load_state_dict(saved["model"])
    return net.eval().to(device)


def pick_stream(net: PhaseHunterNet, stream, **options) -> list[dict]:
    """Pick an ObsPy Stream: any stations, any sampling rate, gaps allowed.

    Traces are grouped by network, station, location and instrument, resampled to the network's rate and put
    in Z, N, E order (1 and 2 stand in for N and E). A missing horizontal is filled with zeros, which the
    network has seen in training. Options go to `pick_array`. Times in the result are UTCDateTime.
    """
    from obspy import Stream

    groups: dict[tuple, dict] = {}
    for trace in stream:
        code = trace.stats
        channel = {"1": "N", "2": "E"}.get(code.channel[-1:], code.channel[-1:])
        if channel in "ZNE" and channel and len(trace):
            key = (code.network, code.station, code.location, code.channel[:-1])
            groups.setdefault(key, {}).setdefault(channel, []).append(trace)
    out = []
    for key, channels in sorted(groups.items()):
        if "Z" not in channels:
            continue
        parts = Stream([t.copy() for traces in channels.values() for t in traces])
        start = min(t.stats.starttime for t in parts)
        samples = round((max(t.stats.endtime for t in parts) - start) * net.rate) + 1
        data = np.zeros((3, samples), dtype=np.float32)
        for row, channel in enumerate("ZNE"):
            for trace in channels.get(channel, []):
                for piece in trace.copy().split() if np.ma.isMaskedArray(trace.data) else [trace.copy()]:
                    piece.detrend("demean")  # per piece, so a gap does not become a step
                    if abs(piece.stats.sampling_rate - net.rate) > 1e-6:
                        piece.resample(net.rate)
                    at = round((piece.stats.starttime - start) * net.rate)
                    values = np.asarray(piece.data, dtype=np.float32)[: samples - at]
                    data[row, at : at + len(values)] = values
        for pick in pick_array(net, data, **options):
            out.append(
                {
                    "network": key[0],
                    "station": key[1],
                    "location": key[2],
                    "phase": pick.phase,
                    "time": start + pick.time,
                    "std": pick.std,
                    "low": start + pick.low,
                    "high": start + pick.high,
                    "probability": pick.probability,
                }
            )
    return sorted(out, key=lambda q: q["time"])
