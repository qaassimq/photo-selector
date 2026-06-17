"""Decode JPEG/RAW to a scoring-ready BGR preview (plan §0.6, §9.1).

RAW: prefer the embedded JPEG preview (fast path); else half-size postprocess.
Never a full-resolution decode. JPEG/PNG: read directly. Output is downscaled to
``settings.preview_long_edge``. ``rawpy`` is a guarded import — JPEG works without it.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import cv2
import numpy as np

from ..config import settings
from ..ingest.scanner import FileRef, is_raw

try:
    import rawpy  # type: ignore
    _HAVE_RAWPY = True
except Exception:  # pragma: no cover
    rawpy = None
    _HAVE_RAWPY = False


class DecodeError(RuntimeError):
    pass


def _resize_long_edge(img: np.ndarray, long_edge: int) -> np.ndarray:
    h, w = img.shape[:2]
    longest = max(h, w)
    if longest <= long_edge:
        return img
    scale = long_edge / float(longest)
    return cv2.resize(img, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)


def _decode_raw(path: str) -> np.ndarray:
    if not _HAVE_RAWPY:
        raise DecodeError(f"rawpy not installed; cannot decode RAW {path}")
    with rawpy.imread(path) as raw:
        # Fast path: embedded JPEG preview.
        try:
            thumb = raw.extract_thumb()
            if thumb.format == rawpy.ThumbFormat.JPEG:
                arr = np.frombuffer(thumb.data, dtype=np.uint8)
                img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if img is not None and min(img.shape[:2]) >= 256:
                    return img
            elif thumb.format == rawpy.ThumbFormat.BITMAP:
                return thumb.data[:, :, ::-1]  # RGB -> BGR
        except Exception:
            pass
        # Fallback: half-size demosaic (never full-res).
        rgb = raw.postprocess(half_size=True, use_camera_wb=True, no_auto_bright=False)
        return np.ascontiguousarray(rgb[:, :, ::-1])  # RGB -> BGR


def _decode_standard(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        # Pillow fallback for formats OpenCV may miss.
        from PIL import Image
        with Image.open(path) as im:
            im = im.convert("RGB")
            return np.ascontiguousarray(np.asarray(im)[:, :, ::-1])
    return img


def decode_preview(ref: FileRef) -> np.ndarray:
    """Return a BGR uint8 preview downscaled to the configured long edge."""
    try:
        img = _decode_raw(ref.path) if is_raw(ref.ext) else _decode_standard(ref.path)
    except DecodeError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise DecodeError(f"failed to decode {ref.path}: {exc}") from exc
    if img is None:
        raise DecodeError(f"decoded empty image: {ref.path}")
    return _resize_long_edge(img, settings.preview_long_edge)


def decode_upload(filename: str, data: bytes) -> np.ndarray:
    """Decode an in-memory uploaded image (JPEG/PNG fast path, RAW via temp file)."""
    ext = (Path(filename).suffix.lower() or ".jpg")
    if not is_raw(ext):
        arr = np.frombuffer(data, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is not None:
            return _resize_long_edge(img, settings.preview_long_edge)
    # RAW, or a format OpenCV's in-memory decoder missed: round-trip via a temp
    # file and reuse the full decode path (rawpy embedded-preview / half-size).
    tmp = tempfile.NamedTemporaryFile(suffix=ext, delete=False)
    try:
        tmp.write(data)
        tmp.close()
        ref = FileRef(path=tmp.name, hash="upload", ext=ext, size=len(data))
        return decode_preview(ref)
    finally:
        try:
            os.unlink(tmp.name)
        except OSError:
            pass
