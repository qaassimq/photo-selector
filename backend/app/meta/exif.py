"""Read EXIF (DateTimeOriginal, camera/lens, orientation) via exifread (plan §9.1).

Guarded so a missing/old exifread or an unreadable file degrades to empty
metadata rather than failing the run.
"""
from __future__ import annotations

from pathlib import Path

try:
    import exifread  # type: ignore
    _HAVE_EXIFREAD = True
except Exception:  # pragma: no cover
    exifread = None
    _HAVE_EXIFREAD = False


def _to_iso(dt_raw: str) -> str | None:
    # EXIF format: "YYYY:MM:DD HH:MM:SS"
    try:
        date_part, time_part = dt_raw.strip().split(" ", 1)
        y, mo, d = date_part.split(":")
        return f"{y}-{mo}-{d}T{time_part}"
    except Exception:
        return None


def read_exif(path: str | Path) -> dict:
    info: dict = {
        "datetime_original": None,
        "make": None,
        "model": None,
        "lens": None,
        "orientation": None,
    }
    if not _HAVE_EXIFREAD:
        return info
    try:
        with open(path, "rb") as fh:
            tags = exifread.process_file(fh, details=False, stop_tag="EXIF LensModel")
    except Exception:
        return info

    def g(key: str):
        v = tags.get(key)
        return str(v).strip() if v is not None else None

    dt = g("EXIF DateTimeOriginal") or g("Image DateTime")
    if dt:
        info["datetime_original"] = _to_iso(dt)
    info["make"] = g("Image Make")
    info["model"] = g("Image Model")
    info["lens"] = g("EXIF LensModel")
    info["orientation"] = g("Image Orientation")
    return info
