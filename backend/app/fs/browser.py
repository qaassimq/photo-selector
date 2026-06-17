"""Server-side folder browsing + native OS folder dialog.

The app binds to 127.0.0.1 and is single-user/local (plan §0.4), so the backend
listing the local filesystem is the intended way to obtain a real absolute path
(browsers never expose one). Two mechanisms:

- ``list_dir`` powers an in-app folder browser (drives → subfolders). Always works.
- ``native_pick`` opens the real OS folder chooser via a short-lived tkinter
  subprocess (isolated from the server's event loop). Best UX where a display +
  tkinter exist; degrades gracefully otherwise.

Listing is strictly read-only (directories only).
"""
from __future__ import annotations

import os
import string
import subprocess
import sys
from pathlib import Path

IS_WINDOWS = os.name == "nt"


def list_drives() -> list[dict]:
    drives = []
    for letter in string.ascii_uppercase:
        root = f"{letter}:\\"
        if os.path.exists(root):
            drives.append({"name": f"{letter}:", "path": root})
    return drives


def list_dir(path: str | None) -> dict:
    """List subdirectories of ``path`` (or drives/root when ``path`` is empty)."""
    if not path:
        drives = list_drives()
        if drives:  # Windows: top level is the drive list
            return {"path": "", "parent": None, "is_root": True, "drives": drives, "entries": []}
        path = "/"  # POSIX root

    p = Path(path)
    if not p.exists() or not p.is_dir():
        raise NotADirectoryError(path)

    entries: list[dict] = []
    with os.scandir(p) as it:
        for e in it:
            try:
                if e.is_dir(follow_symlinks=False) and not e.name.startswith("."):
                    entries.append({"name": e.name, "path": str(Path(e.path))})
            except OSError:
                continue  # skip unreadable entries
    entries.sort(key=lambda x: x["name"].lower())

    # Parent: a drive root (C:\) returns "" so the UI can step back to the drive list.
    if p.parent == p:
        parent = "" if IS_WINDOWS else None
    else:
        parent = str(p.parent)

    return {"path": str(p), "parent": parent, "is_root": False, "drives": [], "entries": entries}


_TK_SCRIPT = (
    "import tkinter as tk\n"
    "from tkinter import filedialog\n"
    "r = tk.Tk(); r.withdraw()\n"
    "try:\n"
    "    r.attributes('-topmost', True)\n"
    "except Exception:\n"
    "    pass\n"
    "p = filedialog.askdirectory(title='Select shoot folder')\n"
    "print(p or '')\n"
)


def native_pick(timeout: float = 600.0) -> dict:
    """Open the native OS folder dialog in a subprocess; return the chosen path."""
    try:
        import tkinter  # noqa: F401
    except Exception:
        return {"available": False, "path": None, "cancelled": False}
    try:
        proc = subprocess.run(
            [sys.executable, "-c", _TK_SCRIPT],
            capture_output=True, text=True, timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return {"available": True, "path": None, "cancelled": True}
    out = (proc.stdout or "").strip()
    if not out:
        return {"available": True, "path": None, "cancelled": True}
    chosen = out.splitlines()[-1].strip()
    if not chosen:
        return {"available": True, "path": None, "cancelled": True}
    return {"available": True, "path": str(Path(chosen)), "cancelled": False}
