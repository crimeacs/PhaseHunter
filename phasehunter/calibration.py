"""Post-hoc calibration of an onset distribution, and the scores that test it.

Works on any non-negative curve over the samples of a window, so a probability trace from PhaseNet or
EQTransformer is calibrated and judged in exactly the same way as this package's own output.

    q = (1 - e) * blur(softmax(T * log p), sigma) + e * uniform

T sharpens or flattens, sigma adds the label scatter that the model cannot see, e is the rate of gross
misses. The three numbers are fitted per phase by likelihood on validation picks, never on test picks.

Three numbers cannot make every interval exact, so `reach` then records how much central probability an interval
needs to hold 50, 68, 80, 90 and 95% of the same validation picks. It sets interval widths and nothing else.

All of this concerns the time of an onset, given that there is one. The chance of "no onset" is not calibrated: it
depends on how much noise the training windows held.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

LEVELS = (0.5, 0.68, 0.8, 0.9, 0.95)


def _blur(p: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """Gaussian blur along the last axis; what would leave the window is put back by renormalising."""
    size = 2 * p.shape[-1]  # zero padding, so nothing wraps around
    frequency = torch.fft.rfftfreq(size, device=p.device)
    out = torch.fft.irfft(torch.fft.rfft(p, size) * torch.exp(-2 * (torch.pi * frequency * sigma).square()), size)
    out = out[..., : p.shape[-1]].clamp_min(0)
    return out / out.sum(-1, keepdim=True).clamp_min(1e-12)


@dataclass
class Calibrator:
    temperature: float = 1.0
    sigma: float = 1.0  # samples
    miss: float = 1e-3
    reach: dict[float, float] = field(default_factory=dict)  # wanted coverage -> central probability to take

    def __call__(self, log_p: torch.Tensor) -> torch.Tensor:
        """Log-curve (n, samples), need not be normalised, to calibrated probabilities (n, samples)."""
        return self._apply(
            log_p, *(torch.tensor(v, device=log_p.device) for v in (self.temperature, self.sigma, self.miss))
        )

    @staticmethod
    def _apply(log_p, temperature, sigma, miss):
        p = torch.softmax(temperature * log_p.float().clamp_min(-60.0), dim=-1)
        return (1 - miss) * _blur(p, sigma) + miss / p.shape[-1]

    @classmethod
    def fit(cls, log_p: torch.Tensor, truth: torch.Tensor, steps: int = 150, limit: int = 20000) -> Calibrator:
        """Maximum likelihood of the labelled onsets (samples) under the calibrated distribution."""
        if len(log_p) > limit:
            pick = torch.randperm(len(log_p), generator=torch.Generator().manual_seed(0))[:limit].to(log_p.device)
            log_p, truth = log_p[pick], truth[pick]
        index = truth.round().long().clamp(0, log_p.shape[-1] - 1)[:, None]
        raw = torch.tensor([0.0, 1.0, -4.0], device=log_p.device, requires_grad=True)
        optimiser = torch.optim.Adam([raw], lr=0.1)
        for _ in range(steps):
            q = cls._apply(log_p, raw[0].exp(), raw[1].exp() + 0.3, torch.sigmoid(raw[2]))
            loss = -q.gather(1, index).clamp_min(1e-12).log().mean()
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
        raw = raw.detach()
        out = cls(float(raw[0].exp()), float(raw[1].exp() + 0.3), float(torch.sigmoid(raw[2])))
        needed = torch.cat([2 * (cdf_at(out(a), b) - 0.5).abs() for a, b in zip(log_p.split(5000), truth.split(5000))])
        out.reach = {level: float(torch.quantile(needed.float(), level)) for level in LEVELS}
        return out


def quantile(p: torch.Tensor, q: float) -> torch.Tensor:
    """Position in samples below which a share q of the probability lies, interpolated within a sample."""
    cdf = p.cumsum(-1)
    i = (cdf < q).sum(-1, keepdim=True).clamp_max(p.shape[-1] - 1)
    above = cdf.gather(-1, i)
    mass = p.gather(-1, i).clamp_min(1e-12)
    return (i + 0.5 - (above - q) / mass)[..., 0]


def cdf_at(p: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Probability below position x (samples); the inverse of `quantile`."""
    i = (x + 0.5).floor().long().clamp(0, p.shape[-1] - 1)[:, None]
    return (p.cumsum(-1).gather(-1, i) - p.gather(-1, i) * (i + 0.5 - x[:, None]))[:, 0].clamp(0, 1)


def calibration_scores(p: torch.Tensor, truth: torch.Tensor, rate: float = 100.0, reach=None) -> dict[str, float]:
    """p: (n, samples) probabilities. truth: (n,) onsets in samples. Times come back in seconds."""
    n, samples = p.shape
    index = truth.round().long().clamp(0, samples - 1)
    cdf = p.cumsum(-1)
    step = (torch.arange(samples, device=p.device) >= index[:, None]).float()
    median = quantile(p, 0.5)
    error = (median - truth).abs() / rate
    out = {
        "n": n,
        "mae": float(error.mean()),
        "mse": float(error.square().mean()),
        "nll": float(-p.gather(1, index[:, None]).clamp_min(1e-12).log().mean()),
        "crps": float((cdf - step).square().sum(-1).mean() / rate),
    }
    for level in LEVELS:
        central = (reach or {}).get(level, level)
        low, high = quantile(p, (1 - central) / 2), quantile(p, (1 + central) / 2)
        out[f"cover{round(100 * level)}"] = float(((truth >= low) & (truth <= high)).float().mean())
        out[f"width{round(100 * level)}"] = float((high - low).median() / rate)
    out["coverage_error"] = float(np.mean([abs(out[f"cover{round(100 * v)}"] - v) for v in LEVELS]))
    # does a wide interval mean a bad pick? Mean error after rejecting the least certain 20%
    width = quantile(p, 0.84) - quantile(p, 0.16)
    keep = width.argsort()[: int(0.8 * n)]
    out["mae_kept80"] = float(error[keep].mean())
    return out
