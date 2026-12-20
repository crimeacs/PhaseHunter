"""Picks on continuous three-component records of any length."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .calibration import Calibrator, quantile
from .net import PHASES, PhaseHunterNet

CALIBRATED_S = 10.0  # calibration is fitted on windows of this length, so it is applied to the same


@dataclass(frozen=True)
class Pick:
    phase: str
    time: float  # seconds from the first sample
    std: float  # seconds; half the 68% interval when the network carries a calibration
    low: float  # 68% interval, seconds from the first sample
    high: float
    probability: float  # that there is an onset of this phase here


def _calibrated(p: np.ndarray, centre: int, others: list[int], half: int, rate: float, calibrator: Calibrator):
    """Median and 68% interval of one pick (samples) from the calibrated distribution around it."""
    reach = round(CALIBRATED_S * rate / 2)
    log_p = np.log(np.maximum(p, 1e-30))
    for other in others:  # another onset of the phase is not uncertainty about this one
        log_p[max(other - half, 0) : other + half + 1] = -1e4
    a = int(np.clip(centre - reach, 0, max(len(p) - 2 * reach, 0)))
    part = log_p[a : a + 2 * reach]
    q = calibrator(torch.from_numpy(part - part.max())[None].float())
    central = calibrator.reach.get(0.68, 0.68)
    return [a + float(quantile(q, level)) for level in (0.5, (1 - central) / 2, (1 + central) / 2)]


def _window_picks(p: np.ndarray, threshold: float, half: int, rate: float, most: int = 8, calibrator=None):
    """Split one window's onset probabilities (samples,) into separate picks.

    The network is trained to share its probability equally when a window holds several onsets of a phase,
    so the mass at one of them is compared with the strongest one plus the chance of no onset at all.
    """
    whole, centres = p.astype(np.float64), []
    p, strongest, out = whole.copy(), None, []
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
        centres.append(centre)
        p[a:b] = 0
    if calibrator is None:
        return out
    again = []
    for i, centre in enumerate(centres):
        middle, low, high = _calibrated(whole, centre, centres[:i] + centres[i + 1 :], half, rate, calibrator)
        again.append((middle / rate, (high - low) / 2 / rate, low / rate, high / rate, out[i][-1]))
    return again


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
    than `separation_s` are one pick, and the most probable reading is kept. Intervals are calibrated if the
    network carries a calibration (`net.calibration`, set by `load`); otherwise they are the network's own.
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
    calibration = getattr(net, "calibration", None) or {}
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
                near = round(separation_s * rate)
                for t, std, low, high, prob in _window_picks(
                    window[k], threshold, near, rate, calibrator=calibration.get(phase)
                ):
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
    """A trained network from a checkpoint file written by this repository, with its calibration if it has one."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    net = PhaseHunterNet(**saved["config"])
    net.load_state_dict(saved["model"])
    net.calibration = {phase: Calibrator(**values) for phase, values in saved.get("calibration", {}).items()}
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
