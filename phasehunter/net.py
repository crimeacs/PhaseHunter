"""Phase picker that returns a probability over onset time, not a single number.

For each phase the network scores every sample of the window plus one extra class, "no onset in this
window". A softmax over those scores is a proper distribution, so one forward pass gives the pick, its
uncertainty, and the probability that there is anything to pick.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

PHASES = ("P", "S")


def normalise(x: Tensor, eps: float = 1e-10) -> Tensor:
    """Remove each channel's mean and divide the window by its largest channel standard deviation."""
    x = x - x.mean(dim=-1, keepdim=True)
    return x / x.std(dim=-1, keepdim=True).amax(dim=-2, keepdim=True).clamp_min(eps)


class ConvBlock(nn.Module):
    def __init__(self, channels: int, kernel: int = 7, expansion: int = 2, dropout: float = 0.0):
        super().__init__()
        hidden = channels * expansion
        self.net = nn.Sequential(
            nn.GroupNorm(1, channels),
            nn.Conv1d(channels, hidden, kernel, padding=kernel // 2),
            nn.GELU(),
            nn.Conv1d(hidden, hidden, kernel, padding=kernel // 2, groups=hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden, channels, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.net(x)


class AttentionBlock(nn.Module):
    """Pre-norm self-attention. Positions are relative, so nothing ties a pick to a place in the window."""

    def __init__(self, dim: int, heads: int = 4, dropout: float = 0.0):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv, self.proj = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * dim, dim))

    @staticmethod
    def _rotate(x: Tensor) -> Tensor:
        length, dim = x.shape[-2:]
        freq = 1000.0 ** (-torch.arange(0, dim, 2, device=x.device, dtype=torch.float32) / dim)
        angle = torch.arange(length, device=x.device, dtype=torch.float32)[:, None] * freq
        cos, sin = angle.cos().to(x.dtype), angle.sin().to(x.dtype)
        even, odd = x[..., ::2], x[..., 1::2]
        return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)

    def forward(self, x: Tensor) -> Tensor:
        b, n, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).reshape(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        drop = self.dropout if self.training else 0.0
        y = F.scaled_dot_product_attention(self._rotate(q), self._rotate(k), v, dropout_p=drop)
        x = x + self.proj(y.transpose(1, 2).reshape(b, n, d))
        return x + self.mlp(self.norm2(x))


@dataclass
class Picks:
    """Per window and phase, shape (batch, 2). Times are seconds from the start of the window."""

    time: Tensor
    std: Tensor
    probability: Tensor
    log_prob: Tensor  # (batch, 2, samples), log density over onset sample given that there is an onset

    def interval(self, level: float, rate: float = 100.0) -> tuple[Tensor, Tensor]:
        """Central interval holding `level` of the probability."""
        cdf = self.log_prob.exp().cumsum(-1)
        low = (cdf < (1 - level) / 2).sum(-1)
        high = (cdf < (1 + level) / 2).sum(-1)
        return low / rate, high / rate


class PhaseHunterNet(nn.Module):
    """U-Net with attention at the bottleneck. Input (batch, 3, samples) at 100 Hz, any length."""

    def __init__(
        self,
        widths: tuple[int, ...] = (32, 48, 64, 96, 160),
        depth: int = 2,
        attention: int = 4,
        dropout: float = 0.1,
        rate: float = 100.0,
    ):
        super().__init__()
        self.config = dict(widths=tuple(widths), depth=depth, attention=attention, dropout=dropout, rate=rate)
        self.rate = rate
        self.stride = 4 ** (len(widths) - 2) * 2  # first step 2, the others 4
        self.stem = nn.Conv1d(3, widths[0], 7, padding=3)
        steps = [2] + [4] * (len(widths) - 2)
        self.encoder, self.down = nn.ModuleList(), nn.ModuleList()
        self.up, self.fuse, self.decoder = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        for a, b, step in zip(widths[:-1], widths[1:], steps):
            self.encoder.append(nn.Sequential(*[ConvBlock(a, dropout=dropout) for _ in range(depth)]))
            self.down.append(nn.Conv1d(a, b, 2 * step + 1, stride=step, padding=step))
            self.up.append(nn.Sequential(nn.Upsample(scale_factor=step, mode="linear"), nn.Conv1d(b, a, 3, padding=1)))
            self.fuse.append(nn.Conv1d(2 * a, a, 1))
            self.decoder.append(nn.Sequential(*[ConvBlock(a, dropout=dropout) for _ in range(depth)]))
        self.middle = nn.ModuleList([AttentionBlock(widths[-1], dropout=dropout) for _ in range(attention)])
        self.sample_head = nn.Sequential(nn.GroupNorm(1, widths[0]), nn.GELU(), nn.Conv1d(widths[0], 2, 7, padding=3))
        self.none_head = nn.Sequential(nn.LayerNorm(widths[-1]), nn.Linear(widths[-1], 2))

    def forward(self, x: Tensor) -> Tensor:
        """Log-probabilities, shape (batch, 2, samples + 1). The last class is "no onset"."""
        samples = x.shape[-1]
        x = F.pad(normalise(x), (0, -samples % self.stride))
        x = self.stem(x)
        skips = []
        for encoder, down in zip(self.encoder, self.down):
            x = encoder(x)
            skips.append(x)
            x = down(x)[..., : -(-x.shape[-1] // down.stride[0])]
        x = x.transpose(1, 2)
        for block in self.middle:
            x = block(x)
        none = self.none_head(x.mean(1))
        x = x.transpose(1, 2)
        for up, fuse, decoder, skip in reversed(list(zip(self.up, self.fuse, self.decoder, skips))):
            x = decoder(fuse(torch.cat((up(x), skip), dim=1)))
        # log(samples) keeps the prior odds of "no onset" independent of the window length
        none = none + torch.log(torch.tensor(float(samples), device=x.device))
        logits = torch.cat((self.sample_head(x)[..., :samples], none[..., None]), dim=-1)
        return logits.float().log_softmax(-1)

    @torch.no_grad()
    def pick(self, x: Tensor) -> Picks:
        """Pick = median of the distribution, which minimises the expected absolute error."""
        logp = self(x)
        p_none = logp[..., -1].exp()
        log_prob = logp[..., :-1].log_softmax(-1)
        p = log_prob.exp()
        t = torch.arange(p.shape[-1], device=p.device, dtype=p.dtype) / self.rate
        mean = (p * t).sum(-1)
        std = ((p * t.square()).sum(-1) - mean.square()).clamp_min(0).sqrt()
        median = (p.cumsum(-1) < 0.5).sum(-1) / self.rate
        return Picks(median, std, 1 - p_none, log_prob)


def onset_loss(logp: Tensor, onset: Tensor, mask: Tensor | None = None, sigma: float = 1.0) -> Tensor:
    """Cross-entropy against a narrow Gaussian around each labelled onset.

    onset: (batch, 2) or (batch, 2, k) in samples. NaN entries are empty; if all are NaN the target is
        "no onset". Several onsets of one phase (Pn and Pg, say) share the target equally.
        So two peaks can mean two arrivals or one uncertain arrival, and the output cannot say which.
    mask: (batch, 2), False where the label is unknown, e.g. an S wave nobody picked.
    sigma: label width in samples; it stands for the sampling error of the label, not analyst error.
    """
    if onset.ndim == 2:
        onset = onset[..., None]
    samples = logp.shape[-1] - 1
    valid = torch.isfinite(onset)
    present = valid.any(-1)
    t = torch.arange(samples, device=logp.device, dtype=logp.dtype)
    centre = torch.where(valid, onset, torch.zeros_like(onset))[..., None].to(logp.dtype)
    each = torch.softmax(-0.5 * ((t - centre) / sigma).square(), dim=-1) * valid[..., None]
    target = each.sum(-2) / valid.sum(-1, keepdim=True).clamp_min(1)
    with_onset = -(target * logp[..., :-1]).sum(-1)
    loss = torch.where(present, with_onset, -logp[..., -1])
    if mask is None:
        return loss.mean()
    return (loss * mask).sum() / mask.sum().clamp_min(1)
