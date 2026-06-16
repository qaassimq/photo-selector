"""Normalize raw metric/cosine values to a common 0-100 sub-score (plan §6.4).

Technical metrics use robust per-batch p5/p95 percentile clipping; cosine scores
use fixed calibrated ranges (per-batch would distort when all frames are
on-topic). ``direction == "lower"`` inverts via ``sub = 100 - sub``.
"""
from __future__ import annotations

import numpy as np

from ..config import settings
from ..criteria.schema import Criterion

EPS = 1e-9


def fit_percentiles(raws: list[float]) -> tuple[float, float]:
    """Return (p5, p95) for a technical criterion's raw values across the batch."""
    arr = np.asarray(raws, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 1.0
    return float(np.percentile(arr, settings.pct_low)), float(np.percentile(arr, settings.pct_high))


def _clip01(x: float) -> float:
    return max(0.0, min(1.0, x))


def normalize(raw: float, criterion: Criterion, norm_ctx: dict[str, tuple[float, float]]) -> float:
    """Map one raw value to a 0-100 sub-score for the given criterion."""
    if criterion.type == "technical":
        p5, p95 = norm_ctx[criterion.id]
        sub = _clip01((raw - p5) / (p95 - p5 + EPS)) * 100.0
    else:  # semantic
        if criterion.uses_negative:
            lo, hi = settings.margin_lo, settings.margin_hi
        else:
            lo, hi = settings.cos_lo, settings.cos_hi
        sub = _clip01((raw - lo) / (hi - lo + EPS)) * 100.0

    if not criterion.higher_is_better:
        sub = 100.0 - sub
    return sub
