"""Unit tests for the classical-CV technical metrics (plan §6.3, §11.3)."""
import cv2
import numpy as np

from app.scoring.cv_scorers import (
    compute_cv_metrics,
    contrast_raw,
    exposure_raw,
    sharpness_raw,
)


def _checker(blur=0):
    img = np.zeros((256, 256, 3), np.uint8)
    img[::16] = 255
    img[:, ::16] = 255
    if blur:
        img = cv2.GaussianBlur(img, (21, 21), blur)
    return img


def test_sharpness_orders_sharp_above_blurry():
    sharp = compute_cv_metrics(_checker(0))
    blurry = compute_cv_metrics(_checker(8))
    assert sharpness_raw(sharp, {}) > sharpness_raw(blurry, {})


def test_contrast_orders_textured_above_flat():
    flat = compute_cv_metrics(np.full((256, 256, 3), 128, np.uint8))
    textured = compute_cv_metrics(_checker(0))
    assert contrast_raw(flat, {}) < contrast_raw(textured, {})
    assert contrast_raw(flat, {}) < 1.0  # flat image ~ zero std


def test_exposure_penalty_dark_and_bright_worse_than_midtone():
    params = {"mid_target": 128, "clip_high": 250, "clip_low": 5}
    dark = compute_cv_metrics(np.full((256, 256, 3), 8, np.uint8))
    bright = compute_cv_metrics(np.full((256, 256, 3), 252, np.uint8))
    mid = compute_cv_metrics(np.full((256, 256, 3), 128, np.uint8))
    assert exposure_raw(mid, params) < exposure_raw(dark, params)
    assert exposure_raw(mid, params) < exposure_raw(bright, params)
    assert exposure_raw(mid, params) < 1.0  # perfectly mid-exposed → ~0 penalty


def test_exposure_detects_highlight_clipping():
    params = {"mid_target": 128, "clip_high": 250, "clip_low": 5}
    bright = compute_cv_metrics(np.full((256, 256, 3), 255, np.uint8))
    # all pixels clipped high → penalty includes ~100% clip + luma deviation
    assert exposure_raw(bright, params) > 100.0


def test_metrics_are_deterministic():
    img = _checker(0)
    a = compute_cv_metrics(img)
    b = compute_cv_metrics(img.copy())
    assert a["sharpness"] == b["sharpness"]
    assert a["contrast"] == b["contrast"]
    assert a["hist"] == b["hist"]
