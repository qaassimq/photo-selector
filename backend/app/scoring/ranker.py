"""Weighted combination, gate/penalty thresholds, and deterministic ranking.

Implements plan §6.5 (combine) and §6.7 (tie-break chain). Pure CPU arithmetic
over cached sub-scores — re-ranking after a weight/threshold edit does zero model
inference.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from ..config import settings
from ..criteria.schema import Criterion

MAX_DT = "9999-12-31T23:59:59"   # missing EXIF DateTimeOriginal sorts last


@dataclass
class ScoreCell:
    criterion_id: str
    raw: float
    sub: float
    effective_sub: float = 0.0
    triggered: bool = False
    weight_norm: float = 0.0


@dataclass
class ScoredImage:
    image_id: int
    filename: str
    exif_dt: Optional[str] = None        # ISO DateTimeOriginal or None
    breakdown: dict[str, ScoreCell] = field(default_factory=dict)
    overall: float = 0.0
    gated: bool = False
    shortlisted: bool = False
    rank: Optional[int] = None


def combine(per_crit: dict[str, ScoreCell], criteria: list[Criterion]) -> tuple[float, bool]:
    """Apply gate/penalty, normalize enabled weights, return (overall, gated)."""
    wsum = sum(c.weight for c in criteria) or 1.0
    overall, gated = 0.0, False
    for c in criteria:
        cell = per_crit[c.id]
        sub = cell.sub
        triggered = False
        # threshold == 0 means "off" (plan §5.2): sub >= 0 always, so never trips.
        if c.threshold > 0 and sub < c.threshold:
            triggered = True
            if c.threshold_mode == "gate":
                gated = True               # sub left unchanged for display
            elif c.threshold_mode == "penalty":
                sub = sub * settings.penalty_factor
        cell.effective_sub = sub
        cell.triggered = triggered
        cell.weight_norm = c.weight / wsum
        overall += (c.weight / wsum) * sub
    return overall, gated


def rank(images: list[ScoredImage], criteria: list[Criterion]) -> list[ScoredImage]:
    """Order the non-gated images by the locked deterministic tie-break chain."""
    sharp_id = next(
        (c.id for c in criteria if c.type == "technical" and c.metric_key == "sharpness"), None
    )
    sem_ids = [c.id for c in criteria if c.type == "semantic"]

    def tb_sharpness(img: ScoredImage) -> float:
        return img.breakdown[sharp_id].effective_sub if sharp_id and sharp_id in img.breakdown else 0.0

    def tb_semantic(img: ScoredImage) -> float:
        if not sem_ids:
            return 0.0
        vals = [img.breakdown[i].effective_sub for i in sem_ids if i in img.breakdown]
        return sum(vals) / len(vals) if vals else 0.0

    shortlist = sorted(
        (img for img in images if not img.gated),
        key=lambda img: (
            -img.overall,
            -tb_sharpness(img),
            -tb_semantic(img),
            img.exif_dt or MAX_DT,
            img.filename,
        ),
    )
    for rank_i, img in enumerate(shortlist, start=1):
        img.rank = rank_i
        img.shortlisted = True
    for img in images:
        if img.gated:
            img.shortlisted = False
            img.rank = None
    return shortlist
