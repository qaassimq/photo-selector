"""Shared pytest fixtures.

Sets PSEL_* env to a throwaway temp dir and forces the deterministic stub CLIP
backend BEFORE any app import, so tests are fast, offline, and never touch the
real ./data or download model weights.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

# --- env must be set before importing app.config (settings is a singleton) ---
_TMP = tempfile.mkdtemp(prefix="psel-test-")
os.environ.setdefault("PSEL_DATA_DIR", str(Path(_TMP) / "data"))
os.environ.setdefault("PSEL_CACHE_DIR", str(Path(_TMP) / "cache"))
os.environ.setdefault("PSEL_MODELS_DIR", str(Path(_TMP) / "models"))
os.environ.setdefault("PSEL_CLIP_BACKEND", "stub")
os.environ.setdefault("PSEL_DEVICE", "cpu")

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from app.config import settings  # noqa: E402
from app.persistence.db import connect  # noqa: E402

settings.ensure_dirs()


@pytest.fixture
def db(tmp_path):
    database = connect(tmp_path / "test.sqlite")
    yield database
    database.close()


def _write_jpeg(path: Path, img_bgr: np.ndarray) -> None:
    cv2.imwrite(str(path), img_bgr)


@pytest.fixture(scope="session")
def sample_shoot():
    """Generate a small, deterministic mixed-quality JPEG shoot in a temp folder."""
    folder = Path(tempfile.mkdtemp(prefix="psel-shoot-"))
    rng = np.random.default_rng(42)
    h = w = 256

    # 1. sharp, well-exposed, high-contrast checkerboard
    checker = np.zeros((h, w, 3), np.uint8)
    checker[::16] = 255
    checker[:, ::16] = 255
    _write_jpeg(folder / "01_sharp.jpg", checker)

    # 2. blurred version of the checkerboard (low sharpness)
    _write_jpeg(folder / "02_blurry.jpg", cv2.GaussianBlur(checker, (21, 21), 8))

    # 3. very dark / underexposed
    dark = (rng.random((h, w, 3)) * 18).astype(np.uint8)
    _write_jpeg(folder / "03_dark.jpg", dark)

    # 4. blown-out / overexposed (clipped highlights)
    bright = np.full((h, w, 3), 252, np.uint8)
    _write_jpeg(folder / "04_bright.jpg", bright)

    # 5. flat mid-gray (low contrast)
    _write_jpeg(folder / "05_flat.jpg", np.full((h, w, 3), 128, np.uint8))

    # 6. detailed natural-ish texture, decent exposure
    tex = (rng.normal(128, 45, (h, w, 3)).clip(0, 255)).astype(np.uint8)
    _write_jpeg(folder / "06_texture.jpg", tex)

    return folder
