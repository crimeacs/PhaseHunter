"""Are the model's arrival times better than the analyst picks? Pieces of the similar-earthquake test.

Two nearby earthquakes recorded at one station give almost the same waveform, so matching the waveforms measures the
delay between their arrivals to a few milliseconds without anyone picking. A picker (human or model) is then judged
by how well the difference of its two picks matches that delay.

What this can and cannot show: scatter, and lateness that grows as signals get weaker. A delay shared by every pick
cancels in the difference and stays invisible.

Rules, fixed before any score was computed (2026-12-20):
- earthquakes from 2019 on, at most 1 km apart by catalog location, same station and sensor, analyst P and S picks;
- the waveform match is centred near the ANALYST pick (with random offsets), so any selection favours the analysts;
- a pair counts only if the match is good (correlation >= 0.9, no rival peak within 0.1 of it) and two different
  frequency bands agree on the delay within 10 ms. Neither rule looks at a model;
- every picker is scored on the same pairs;
- "better than the analysts" means: the 95% interval of MAE(analyst) - MAE(model) lies above zero, with whole 10 km
  map cells resampled, for every seed, in Northern and Southern California alike. P and S are judged separately.

Added after a plumbing run on 2018 data, before any 2019-2025 score:
- the pair test rewards consistency. A picker that always marks the loudest peak would pass it, so such a decoy is
  scored alongside;
- the family test closes that hole. At one station, a family is a hub earthquake and its matches. Waveform delays
  carry every other member's analyst pick over to this member, and the median of at least 7 of them is the reference.
  Analyst and model are both scored against it; the analyst's own pick of this record is never in it. An offset
  shared by all analysts is still invisible;
- "better than one analyst pick" needs the same MAE rule as above to hold in the family test too.
"""

from __future__ import annotations

import numpy as np
import torch

BANDS = ((1.0, 10.0), (2.0, 20.0))  # Hz
MIN_CC, RIVAL, AGREE = 0.9, 0.1, 1.0  # correlation, correlation, samples


def choose_pairs(xyz, station, event, rng, radius=1.0, per_station=400, per_event=20, limit=40000):
    """Rows (i, j) of records at the same station whose earthquakes lie within `radius` km of each other."""
    from scipy.spatial import cKDTree

    station, event, found = np.asarray(station), np.asarray(event), []
    order = np.argsort(station, kind="stable")
    for rows in np.split(order, np.flatnonzero(np.diff(np.unique(station, return_inverse=True)[1][order])) + 1):
        if len(rows) < 2:
            continue
        near = cKDTree(xyz[rows]).query_pairs(radius, output_type="ndarray")
        near = rows[near] if len(near) else np.empty((0, 2), int)
        near = near[event[near[:, 0]] != event[near[:, 1]]]
        found.append(near[rng.permutation(len(near))[: 5 * per_station]])
    out, used, at_station = [], {}, {}
    pairs = np.concatenate(found) if found else np.empty((0, 2), int)
    for i, j in pairs[rng.permutation(len(pairs))]:
        if (
            at_station.get(station[i], 0) >= per_station
            or max(used.get(event[i], 0), used.get(event[j], 0)) >= per_event
        ):
            continue
        at_station[station[i]] = at_station.get(station[i], 0) + 1
        used[event[i]], used[event[j]] = used.get(event[i], 0) + 1, used.get(event[j], 0) + 1
        out.append((i, j))
        if len(out) == limit:
            break
    return np.array(out, int).reshape(-1, 2)


def choose_families(xyz, station, event, rng, radius=0.5, hubs=1000, per_station=8, size=40):
    """Rows (hub, member): hubs with many neighbours at one station, no record used twice."""
    from scipy.spatial import cKDTree

    station, event, out, taken = np.asarray(station), np.asarray(event), [], set()
    names = np.unique(station)
    for name in names[rng.permutation(len(names))]:
        rows, here = np.flatnonzero(station == name), 0
        if len(rows) < 12:
            continue
        tree = cKDTree(xyz[rows])
        for h in rng.permutation(len(rows)):
            if rows[h] in taken:
                continue
            near = [k for k in rows[tree.query_ball_point(xyz[rows[h]], radius)] if k not in taken]
            near = np.array([k for k in near if event[k] != event[rows[h]]], int)
            if len(near) < 11:
                continue
            near = near[rng.permutation(len(near))[:size]]
            taken.update([int(rows[h]), *near.tolist()])
            out.extend((rows[h], k) for k in near)
            here += 1
            if here == per_station:
                break
    out = np.array(out, int).reshape(-1, 2)
    heads = np.unique(out[:, 0])
    return out[np.isin(out[:, 0], heads[rng.permutation(len(heads))[:hubs]])]


def family_reference(hub, member, delay, analyst, least: int = 7):
    """Analyst onset of every family record, estimated from the other members only (samples).

    hub, member, delay: matched pairs; delay = onset in member - onset in hub. analyst: one pick per record.
    Returns records, references and hubs.
    """
    records, reference, family = [], [], []
    for h in np.unique(hub):
        mine = hub == h
        who, late = np.r_[h, member[mine]], np.r_[0.0, delay[mine]]
        if len(who) < least + 1:
            continue
        at_hub = analyst[who] - late
        for k in range(len(who)):
            records.append(who[k])
            reference.append(np.median(np.delete(at_hub, k)) + late[k])
            family.append(h)
    return np.array(records, int), np.array(reference), np.array(family, int)


def bandpass(x: torch.Tensor, low: float, high: float, rate: float = 100.0) -> torch.Tensor:
    """Zero-phase Butterworth-shaped filter, so that it moves no arrival."""
    n = x.shape[-1]
    f = torch.fft.rfftfreq(2 * n, 1 / rate, device=x.device)
    gain = 1 / (1 + (low / f.clamp_min(1e-6)) ** 8) / (1 + (f / high) ** 8)
    return torch.fft.irfft(torch.fft.rfft(x - x.mean(-1, keepdim=True), 2 * n) * gain, 2 * n)[..., :n]


def take(x: torch.Tensor, start: torch.Tensor, length: int) -> torch.Tensor:
    """x (n, channels, samples) from integer `start` (n,), zeros outside."""
    at = start[:, None] + torch.arange(length, device=x.device)
    ok = (at >= 0) & (at < x.shape[-1])
    at = at.clamp(0, x.shape[-1] - 1)[:, None].expand(-1, x.shape[1], -1)
    return x.gather(-1, at) * ok[:, None]


def match(a: torch.Tensor, b: torch.Tensor, ca, cb, before: int, length: torch.Tensor, reach: int = 150):
    """Delay (onset in b) - (onset in a), in samples, by normalised correlation over several channels.

    ca, cb: integer centres (n,). The template is `length` samples of a starting `before` ahead of ca.
    Returns delay, correlation, and the margin over the best peak more than 5 samples away.
    """
    most = int(length.max())
    template = take(a, ca - before, most)
    inside = (torch.arange(most, device=a.device) < length[:, None]).float()[:, None]
    count = inside.sum(-1, keepdim=True)
    template = (template - (template * inside).sum(-1, keepdim=True) / count) * inside
    moving = take(b, cb - before - reach, most + 2 * reach).unfold(-1, most, 1)  # (n, channels, lags, most)
    w = inside[:, :, None]
    moving = (moving - (moving * w).sum(-1, keepdim=True) / count[:, :, None]) * w
    top = (moving * template[:, :, None]).sum((1, 3))
    bottom = template.square().sum((1, 2))[:, None] * moving.square().sum((1, 3))
    cc = top / bottom.clamp_min(1e-20).sqrt()
    best = cc.argmax(-1)
    peak = cc.gather(1, best[:, None])[:, 0]
    i = best.clamp(1, cc.shape[-1] - 2)
    left, mid, right = (cc.gather(1, (i + k)[:, None])[:, 0] for k in (-1, 0, 1))
    shift = 0.5 * (left - right) / (left - 2 * mid + right).clamp_max(-1e-9)
    lags = torch.arange(cc.shape[-1], device=cc.device)
    # rivals are other local maxima; the flank of the main peak is not one
    local = torch.zeros_like(cc, dtype=torch.bool)
    local[:, 1:-1] = (cc[:, 1:-1] >= cc[:, :-2]) & (cc[:, 1:-1] >= cc[:, 2:])
    rival = cc.masked_fill(~local | ((lags - best[:, None]).abs() <= 5), -1).amax(-1)
    edge = (best == 0) | (best == cc.shape[-1] - 1)
    return (cb - ca) + (i - reach) + shift.clamp(-1, 1), peak.masked_fill(edge, 0.0), peak - rival


def aic_pick(x: torch.Tensor, start: torch.Tensor, length: int = 300) -> torch.Tensor:
    """Classic label-free onset: the split of the window that best separates quiet from loud (Maeda 1985)."""
    w = take(x[:, None] if x.dim() == 2 else x, start, length)[:, 0]
    w = w - w.mean(-1, keepdim=True)
    n = torch.arange(1, length + 1, device=w.device, dtype=w.dtype)
    one, two = w.cumsum(-1), w.square().cumsum(-1)
    total1, total2 = one[:, -1:], two[:, -1:]
    floor = (total2 / length * 1e-8).clamp_min(1e-30)
    left = torch.maximum(two / n - (one / n).square(), floor)
    rest = (length - n).clamp_min(1)
    right = torch.maximum((total2 - two) / rest - ((total1 - one) / rest).square(), floor)
    score = n * left.log() + (length - n - 1) * right.log()
    score[:, :10], score[:, -10:] = torch.inf, torch.inf
    return start + score.argmin(-1) + 1


def summary(error: np.ndarray) -> dict:
    """error: seconds, (difference of two picks) - (delay from waveform matching)."""
    a = np.abs(error)
    low, high = np.percentile(error, [16, 84])
    return dict(
        n=len(error), bias=float(np.median(error)), mae=float(a.mean()), median=float(np.median(a)), spread=float((high - low) / 2),
        within20ms=float((a <= 0.02).mean()), within50ms=float((a <= 0.05).mean()), over500ms=float((a > 0.5).mean()),
        per_pick_spread=float((high - low) / 2 / np.sqrt(2)),
    )  # fmt: skip


def advantage(human: np.ndarray, model: np.ndarray, cell: np.ndarray, rounds: int = 2000, seed: int = 0):
    """MAE(human) - MAE(model) and its 95% interval, resampling whole map cells."""
    gain = np.abs(human) - np.abs(model)
    code = np.unique(cell, return_inverse=True)[1]
    total, count = np.bincount(code, gain), np.bincount(code)
    draw = np.random.default_rng(seed).integers(0, len(total), (rounds, len(total)))
    boot = total[draw].sum(1) / count[draw].sum(1)
    return float(gain.mean()), *(float(v) for v in np.percentile(boot, [2.5, 97.5]))
