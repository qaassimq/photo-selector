"""Deterministic classical-CV technical metrics via OpenCV (plan §6.3, §7.1).

All metrics run on the ~1024px preview. ``compute_cv_metrics`` produces a cache-
able dict (including a 256-bin luma histogram), so changing an exposure
criterion's clip thresholds re-scores from cache with no image re-decode.
"""
from __future__ import annotations

from typing import Callable

import cv2
import numpy as np


def compute_cv_metrics(img_bgr: np.ndarray) -> dict:
    """Compute the base classical-CV metrics for one preview (BGR uint8)."""
    if img_bgr.ndim == 3:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)   # = luma 0.299R+0.587G+0.114B
    else:
        gray = img_bgr
    gray = gray.astype(np.uint8, copy=False)

    # Sharpness: variance of the Laplacian (higher = sharper).
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    # Luma stats for exposure.
    mean_luma = float(gray.mean())
    median_luma = float(np.median(gray))

    # RMS contrast = std of grayscale intensity.
    contrast = float(gray.std())

    # 256-bin histogram lets exposure clip thresholds be re-evaluated from cache.
    hist = np.bincount(gray.reshape(-1), minlength=256).astype(int)
    n_pixels = int(gray.size)

    return {
        "sharpness": sharpness,
        "mean_luma": mean_luma,
        "median_luma": median_luma,
        "contrast": contrast,
        "hist": hist.tolist(),
        "n_pixels": n_pixels,
    }


def _pct_clipped(cv: dict, clip_high: float, clip_low: float) -> tuple[float, float]:
    hist = np.asarray(cv["hist"], dtype=np.float64)
    n = float(cv["n_pixels"]) or 1.0
    hi = int(round(clip_high))
    lo = int(round(clip_low))
    pct_high = float(hist[hi:].sum()) / n * 100.0
    pct_low = float(hist[: lo + 1].sum()) / n * 100.0
    return pct_high, pct_low


def sharpness_raw(cv: dict, params: dict) -> float:
    return cv["sharpness"]


def contrast_raw(cv: dict, params: dict) -> float:
    return cv["contrast"]


def exposure_raw(cv: dict, params: dict) -> float:
    """Exposure *deviation penalty* (higher = worse → criterion direction 'lower').

    Combines distance of median luma from the mid-target with the fraction of
    clipped highlight/shadow pixels (percent, weighted 1:1 with luma units).
    """
    mid_target = float(params.get("mid_target", 128))
    clip_high = float(params.get("clip_high", 250))
    clip_low = float(params.get("clip_low", 5))
    pct_high, pct_low = _pct_clipped(cv, clip_high, clip_low)
    return abs(cv["median_luma"] - mid_target) + (pct_high + pct_low)


def exposure_detail(cv: dict, params: dict) -> dict:
    """Human-readable exposure components for the score breakdown panel."""
    clip_high = float(params.get("clip_high", 250))
    clip_low = float(params.get("clip_low", 5))
    pct_high, pct_low = _pct_clipped(cv, clip_high, clip_low)
    return {
        "mean_luma": round(cv["mean_luma"], 2),
        "median_luma": round(cv["median_luma"], 2),
        "pct_clip_high": round(pct_high, 3),
        "pct_clip_low": round(pct_low, 3),
    }


# metric_key -> scorer(cv_dict, params) -> raw float  (plan §6.2 router target)
TECH_SCORERS: dict[str, Callable[[dict, dict], float]] = {
    "sharpness": sharpness_raw,
    "exposure": exposure_raw,
    "contrast": contrast_raw,
}
