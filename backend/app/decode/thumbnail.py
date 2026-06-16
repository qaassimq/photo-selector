"""Generate and cache disk thumbnails keyed by file hash (plan §9.1)."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ..config import settings


def thumb_path_for(file_hash: str) -> Path:
    return settings.thumbs_dir / f"{file_hash}.jpg"


def make_thumbnail(img_bgr: np.ndarray, file_hash: str, *, long_edge: int | None = None) -> str:
    """Write a JPEG thumbnail for the preview and return its path (idempotent)."""
    settings.thumbs_dir.mkdir(parents=True, exist_ok=True)
    out = thumb_path_for(file_hash)
    if out.exists():
        return str(out)
    le = long_edge or settings.thumb_long_edge
    h, w = img_bgr.shape[:2]
    longest = max(h, w)
    if longest > le:
        scale = le / float(longest)
        thumb = cv2.resize(img_bgr, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
    else:
        thumb = img_bgr
    cv2.imwrite(str(out), thumb, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    return str(out)
