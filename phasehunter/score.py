"""Scores on the published pick-benchmark windows (Muenchmeyer et al., 2022), tasks 1 to 3.

Every target pick counts, including gross misses, and "rmse" is what the paper's tables print as sigma.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from .windows import Prepared, cut


def context_start(start: int, stop: int, samples: int, length: int) -> int:
    """Window of `length` centred on the target window (never on the pick), moved to stay in the trace."""
    begin = (start + stop) // 2 - length // 2
    return int(np.clip(begin, 0, max(samples - length, 0)))


def match_targets(index: pd.DataFrame, table: pd.DataFrame) -> np.ndarray:
    """Row of `index` for every target, or -1.

    A name that one trace carries settles it. INSTANCE uses the same names in its earthquake and noise files;
    there the target's type decides, since a window with a labelled phase cannot come from a noise recording.
    What is still ambiguous needs the benchmark's trace number and the name to agree.
    """

    def only(keys: pd.Series, wanted: pd.Series) -> np.ndarray:
        unique = keys.drop_duplicates(keep=False)
        return wanted.map(pd.Series(unique.index, index=unique.to_numpy())).fillna(-1).astype(int).to_numpy()

    index, names = index.reset_index(drop=True), table["trace_name"].astype(str)
    found = only(index["trace_name"].astype(str), names)
    if "category" in index:
        kept = index["category"].fillna("").astype(str).str.lower() == "noise"
        asked = table["trace_type"] == "noise" if "trace_type" in table else pd.Series(False, index=table.index)
        mark = {True: "noise ", False: "event "}
        typed = only(kept.map(mark) + index["trace_name"].astype(str), asked.map(mark) + names)
        found = np.where(found >= 0, found, typed)
    place = pd.Series(np.arange(len(index)), index=index["target_idx"].to_numpy())
    by_place = table["trace_idx"].map(place[place.index >= 0]).fillna(-1).astype(int).to_numpy()
    agree = (by_place >= 0) & (index["trace_name"].astype(str).to_numpy()[by_place] == names.to_numpy())
    return np.where(found >= 0, found, np.where(agree, by_place, -1))


class Targets(torch.utils.data.Dataset):
    def __init__(self, data: Prepared, table: pd.DataFrame, length: int = 3000):
        rows = match_targets(data.index, table)
        self.missing = int((rows < 0).sum())
        self.table = table[rows >= 0].reset_index(drop=True)
        self.rows = rows[rows >= 0]
        self.data, self.length = data, length
        self.start = self.table["start_sample"].to_numpy().astype(int)
        self.stop = self.table["end_sample"].to_numpy().astype(int)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = int(self.rows[i])
        begin = context_start(self.start[i], self.stop[i], int(self.data.samples[row]), self.length)
        low = max(self.start[i] - begin, 0)
        high = min(self.stop[i] - begin, self.length)
        x = cut(self.data.wave(row), begin, self.length)
        return torch.from_numpy(x), begin, low, high


def restrict(log_prob: torch.Tensor, low: torch.Tensor, high: torch.Tensor) -> torch.Tensor:
    """Condition onset log-probabilities (n, phases, samples) on the onset lying in [low, high)."""
    t = torch.arange(log_prob.shape[-1], device=log_prob.device)
    inside = (t >= low[:, None]) & (t < high[:, None])
    return log_prob.masked_fill(~inside[:, None], -torch.inf).log_softmax(-1)


def summarise(log_prob: torch.Tensor) -> dict[str, torch.Tensor]:
    """Location and spread, in samples, of onset distributions (..., samples)."""
    p = log_prob.exp()
    t = torch.arange(p.shape[-1], device=p.device, dtype=p.dtype)
    cdf = p.cumsum(-1)
    mean = (p * t).sum(-1)
    out = {"mean": mean, "mode": p.argmax(-1).float(), "std": (p * (t - mean[..., None]).square()).sum(-1).sqrt()}
    for name, q in dict(median=0.5, lo68=0.16, hi68=0.84, lo95=0.025, hi95=0.975).items():
        out[name] = (cdf < q).sum(-1).float()
    return out


def onset_scores(error_s: np.ndarray, outlier_s: float = 0.45) -> dict[str, float]:
    e = np.asarray(error_s, dtype=float)
    a = np.abs(e)
    return dict(
        n=len(e),
        mae=float(a.mean()),
        rmse=float(np.sqrt(np.mean(e**2))),
        bias=float(e.mean()),
        median_abs=float(np.median(a)),
        within_0_1=float((a <= 0.1).mean()),
        outliers=float((a > outlier_s).mean()),
    )


def auc(positive: np.ndarray, negative: np.ndarray) -> float:
    """Probability that a positive scores above a negative; ties count half."""
    from scipy.stats import rankdata

    rank = rankdata(np.concatenate((positive, negative)))
    n, m = len(positive), len(negative)
    return float((rank[:n].sum() - n * (n + 1) / 2) / (n * m))
