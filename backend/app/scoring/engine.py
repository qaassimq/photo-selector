"""Scoring engine: router + full per-batch pipeline (plan §6.2, §6.6).

Consumes per-image artifacts (cached CLIP embedding + classical-CV metrics) plus
the enabled criteria, and produces normalized, weighted, ranked results. Only the
upstream *encoding* touches the model; everything here is pure CPU arithmetic, so
re-ranking after a weight/threshold edit is O(n·criteria) with no inference.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from ..criteria.schema import Criterion
from .cv_scorers import TECH_SCORERS, exposure_detail
from .normalizer import fit_percentiles, normalize
from .ranker import ScoreCell, ScoredImage, combine, rank
from .semantic_scorer import EmbeddingBackend, encode_prompts, semantic_raw


@dataclass
class ImageArtifact:
    image_id: int
    filename: str
    cv: dict
    embedding: Optional[np.ndarray] = None
    exif_dt: Optional[str] = None


@dataclass
class ScoreResult:
    all: list[ScoredImage]
    shortlist: list[ScoredImage]
    criteria: list[Criterion]


def route(criterion: Criterion, art: ImageArtifact, prompt_cache: dict) -> float:
    """Dispatch one criterion to its scorer and return the raw value (plan §6.2)."""
    if criterion.type == "technical":
        return TECH_SCORERS[criterion.metric_key](art.cv, criterion.params)
    return semantic_raw(art.embedding, criterion, prompt_cache)


def score_images(
    artifacts: list[ImageArtifact],
    criteria: list[Criterion],
    *,
    backend: Optional[EmbeddingBackend] = None,
    prompt_cache: Optional[dict] = None,
) -> ScoreResult:
    crits = [c for c in criteria if c.enabled]

    needs_prompts = any(c.type == "semantic" for c in crits)
    if needs_prompts and prompt_cache is None:
        if backend is None:
            raise ValueError("semantic criteria present but no backend/prompt_cache provided")
        prompt_cache = encode_prompts(crits, backend)
    prompt_cache = prompt_cache or {}

    # Pass 1 — gather raws.
    raws: dict[str, list[float]] = {c.id: [] for c in crits}
    raw_by_img: dict[int, dict[str, float]] = {}
    for art in artifacts:
        rb: dict[str, float] = {}
        for c in crits:
            r = route(c, art, prompt_cache)
            rb[c.id] = r
            raws[c.id].append(r)
        raw_by_img[art.image_id] = rb

    # Pass 2 — fit per-batch percentiles for technical metrics only.
    norm_ctx = {c.id: fit_percentiles(raws[c.id]) for c in crits if c.type == "technical"}

    # Pass 3 — normalize, combine, assemble breakdown.
    scored: list[ScoredImage] = []
    for art in artifacts:
        per_crit: dict[str, ScoreCell] = {}
        for c in crits:
            raw = raw_by_img[art.image_id][c.id]
            sub = normalize(raw, c, norm_ctx)
            per_crit[c.id] = ScoreCell(criterion_id=c.id, raw=raw, sub=sub, effective_sub=sub)
        si = ScoredImage(
            image_id=art.image_id, filename=art.filename, exif_dt=art.exif_dt, breakdown=per_crit
        )
        si.overall, si.gated = combine(per_crit, crits)
        scored.append(si)

    shortlist = rank(scored, crits)
    return ScoreResult(all=scored, shortlist=shortlist, criteria=crits)


def breakdown_to_dict(si: ScoredImage, criteria: list[Criterion], artifacts_by_id: dict[int, ImageArtifact]) -> dict:
    """Build the per-image score-breakdown JSON object (plan §6.8)."""
    by_id = {c.id: c for c in criteria}
    cells = []
    for cid, cell in si.breakdown.items():
        c = by_id.get(cid)
        if c is None:
            continue
        entry = {
            "criterion_id": c.id,
            "name": c.name,
            "type": c.type,
            "raw": round(cell.raw, 4),
            "sub": round(cell.sub, 2),
            "effective_sub": round(cell.effective_sub, 2),
            "weight_norm": round(cell.weight_norm, 4),
            "threshold": c.threshold,
            "threshold_mode": c.threshold_mode,
            "triggered": cell.triggered,
            "higher_is_better": c.higher_is_better,
        }
        if c.type == "technical":
            entry["metric_key"] = c.metric_key
            if c.metric_key == "exposure":
                art = artifacts_by_id.get(si.image_id)
                if art is not None:
                    entry["detail"] = exposure_detail(art.cv, c.params)
        else:
            entry["prompt_pos"] = c.prompt_pos
            entry["prompt_neg"] = c.prompt_neg
        cells.append(entry)
    cells.sort(key=lambda e: e["weight_norm"], reverse=True)
    return {
        "image_id": si.image_id,
        "overall": round(si.overall, 2),
        "rank": si.rank,
        "shortlisted": si.shortlisted,
        "gated": si.gated,
        "criteria": cells,
    }
