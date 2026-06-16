"""Recursively enumerate a shoot folder and filter to supported images (plan §9.1).

Idempotency hash is derived from path + size + mtime so unchanged files reuse
cached artifacts across runs without a content read.
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

from ..config import settings


@dataclass(frozen=True)
class FileRef:
    path: str
    hash: str
    ext: str
    size: int


def file_hash(path: Path, size: int, mtime_ns: int) -> str:
    key = f"{path.resolve()}|{size}|{mtime_ns}".encode("utf-8")
    return hashlib.sha1(key).hexdigest()


def scan_folder(folder: str | Path) -> list[FileRef]:
    root = Path(folder)
    if not root.exists() or not root.is_dir():
        raise NotADirectoryError(f"not a directory: {folder}")
    exts = set(settings.supported_exts)
    refs: list[FileRef] = []
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in filenames:
            ext = Path(name).suffix.lower()
            if ext not in exts:
                continue
            p = Path(dirpath) / name
            try:
                st = p.stat()
            except OSError:
                continue
            refs.append(FileRef(path=str(p), hash=file_hash(p, st.st_size, st.st_mtime_ns), ext=ext, size=st.st_size))
    refs.sort(key=lambda r: r.path.lower())
    return refs


def is_raw(ext: str) -> bool:
    return ext.lower() in set(settings.supported_raw)
