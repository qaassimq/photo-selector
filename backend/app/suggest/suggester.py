"""Suggest criteria from one sample photo (zero-shot, offline).

Because the locked semantic model is OpenCLIP (an image-text matcher, not a
caption generator), "AI analysis" here = zero-shot ranking of the uploaded image
against a curated library of event-photography prompts. The top matches are
returned as ready-to-add *semantic* criteria; the classical-CV metrics of the
same image are returned as recommended *technical* criteria with their readings.

No new heavy dependency: it reuses the existing CLIP backend (real OpenCLIP when
available, deterministic stub otherwise) and the CV scorers.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from ..config import settings
from ..scoring.cv_scorers import compute_cv_metrics, exposure_detail
from ..scoring.semantic_scorer import EmbeddingBackend, get_backend

# Curated candidate library for event / wedding / portrait photography.
# Each entry becomes an addable semantic criterion if it matches the photo.
CANDIDATE_LIBRARY: list[dict] = [
    # --- Emotion ---
    {"name": "People crying", "category": "Emotion", "prompt_pos": "people crying",
     "prompt_neg": "people crying tears of joy, happy, laughing"},
    {"name": "Tears of joy", "category": "Emotion", "prompt_pos": "people crying tears of joy, overjoyed",
     "prompt_neg": "people crying from sadness or grief"},
    {"name": "Showing sadness", "category": "Emotion", "prompt_pos": "people showing sadness",
     "prompt_neg": "people smiling and happy"},
    {"name": "Genuine smile", "category": "Emotion", "prompt_pos": "a person with a genuine happy smile"},
    {"name": "Laughter", "category": "Emotion", "prompt_pos": "people laughing joyfully"},
    {"name": "Surprise", "category": "Emotion", "prompt_pos": "people looking surprised or shocked"},
    {"name": "Emotional embrace", "category": "Emotion", "prompt_pos": "people sharing an emotional embrace or hug"},
    # --- Moments ---
    {"name": "A kiss", "category": "Moments", "prompt_pos": "a couple sharing a kiss"},
    {"name": "Bride and groom together", "category": "Moments", "prompt_pos": "the bride and groom together"},
    {"name": "Cutting the cake", "category": "Moments", "prompt_pos": "cutting the wedding cake"},
    {"name": "Speech or toast", "category": "Moments", "prompt_pos": "a person giving a speech or toast with a microphone"},
    {"name": "People dancing", "category": "Moments", "prompt_pos": "people dancing at a party"},
    {"name": "Group celebration", "category": "Moments", "prompt_pos": "a group of people celebrating together"},
    {"name": "Ring exchange", "category": "Moments", "prompt_pos": "exchanging wedding rings"},
    {"name": "Confetti moment", "category": "Moments", "prompt_pos": "confetti or flower petals thrown in the air"},
    # --- People ---
    {"name": "Candid portrait", "category": "People", "prompt_pos": "a candid close-up portrait of a person"},
    {"name": "Couple portrait", "category": "People", "prompt_pos": "a romantic portrait of a couple"},
    {"name": "Children", "category": "People", "prompt_pos": "children playing"},
    {"name": "Group photo", "category": "People", "prompt_pos": "a posed group photo of many people"},
    {"name": "Eye contact", "category": "People", "prompt_pos": "a person looking directly at the camera"},
    # --- Composition / look ---
    {"name": "Shallow depth of field", "category": "Composition",
     "prompt_pos": "a photo with a blurry background and shallow depth of field"},
    {"name": "Silhouette", "category": "Composition", "prompt_pos": "a silhouette against bright light"},
    {"name": "Golden hour light", "category": "Composition", "prompt_pos": "a photo taken during golden hour with warm light"},
    {"name": "Black and white", "category": "Composition", "prompt_pos": "a black and white photograph"},
    {"name": "Detail close-up", "category": "Composition", "prompt_pos": "an extreme close-up detail shot"},
    {"name": "Wide establishing shot", "category": "Composition", "prompt_pos": "a wide establishing shot of a venue"},
]

# model_tag -> candidate text embeddings (encoded once per process/model)
_EMB_CACHE: dict[str, np.ndarray] = {}


def _candidate_embeddings(backend: EmbeddingBackend) -> np.ndarray:
    key = backend.model_tag
    if key not in _EMB_CACHE:
        _EMB_CACHE[key] = backend.encode_texts([c["prompt_pos"] for c in CANDIDATE_LIBRARY])
    return _EMB_CACHE[key]


def _confidence(cos: float) -> float:
    lo, hi = settings.cos_lo, settings.cos_hi
    return round(max(0.0, min(1.0, (cos - lo) / (hi - lo))) * 100.0, 1)


def _semantic_suggestion(entry: dict, cos: float) -> dict:
    return {
        "type": "semantic",
        "name": entry["name"],
        "category": entry["category"],
        "prompt_pos": entry["prompt_pos"],
        "prompt_neg": entry.get("prompt_neg"),
        "weight": 0.25 if entry["category"] == "Emotion" else 0.2,
        "direction": "higher",
        "threshold": 0,
        "threshold_mode": "penalty",
        "confidence": _confidence(cos),
        "cosine": round(float(cos), 4),
    }


def _technical_suggestions(cv: dict) -> list[dict]:
    detail = exposure_detail(cv, {"clip_high": 250, "clip_low": 5})
    return [
        {"type": "technical", "name": "Sharpness", "category": "Technical", "metric_key": "sharpness",
         "params": {}, "weight": 0.25, "direction": "higher", "threshold": 0, "threshold_mode": "penalty",
         "reading": f"variance-of-Laplacian ~ {cv['sharpness']:.0f}",
         "rationale": "Rewards in-focus frames; raise weight or add a gate to drop soft shots."},
        {"type": "technical", "name": "Exposure", "category": "Technical", "metric_key": "exposure",
         "params": {"mid_target": 128, "clip_high": 250, "clip_low": 5},
         "weight": 0.15, "direction": "lower", "threshold": 0, "threshold_mode": "penalty",
         "reading": f"median luma {detail['median_luma']:.0f}, "
                    f"clip hi {detail['pct_clip_high']:.1f}% / lo {detail['pct_clip_low']:.1f}%",
         "rationale": "Penalizes under/over-exposure and clipping (deviation, lower is better)."},
        {"type": "technical", "name": "Contrast", "category": "Technical", "metric_key": "contrast",
         "params": {}, "weight": 0.1, "direction": "higher", "threshold": 0, "threshold_mode": "penalty",
         "reading": f"RMS contrast (std) ~ {cv['contrast']:.0f}",
         "rationale": "Rewards punchy tonal range; lower-priority technical signal."},
    ]


def suggest_from_image(
    image_bgr: np.ndarray,
    existing_names: Optional[set[str]] = None,
    existing_prompts: Optional[set[str]] = None,
    *,
    top_k: int = 6,
) -> dict:
    """Analyze one image and return suggested semantic + technical criteria."""
    existing_names = {n.strip().lower() for n in (existing_names or set())}
    existing_prompts = existing_prompts or set()

    backend = get_backend()
    e_img = backend.encode_images([image_bgr])[0]
    cand = _candidate_embeddings(backend)
    sims = cand @ e_img  # cosine (both L2-normalized)

    ranked = sorted(zip(CANDIDATE_LIBRARY, sims), key=lambda t: float(t[1]), reverse=True)
    semantic: list[dict] = []
    for entry, cos in ranked:
        if entry["name"].lower() in existing_names or entry["prompt_pos"] in existing_prompts:
            continue
        semantic.append(_semantic_suggestion(entry, float(cos)))
        if len(semantic) >= top_k:
            break

    cv = compute_cv_metrics(image_bgr)
    technical = [
        t for t in _technical_suggestions(cv) if t["name"].lower() not in existing_names
    ]

    return {
        "backend": backend.name,
        "model": backend.model_tag,
        "is_real_model": backend.name != "stub",
        "semantic": semantic,
        "technical": technical,
    }
