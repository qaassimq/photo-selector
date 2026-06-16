"""Device selection: CUDA only if available and with enough free VRAM (plan §0.6).

On the production RTX 3070 this returns "cuda"; on the dev MX350 (2 GB) or any
torch-less environment it returns "cpu". An explicit PSEL_DEVICE override wins.
"""
from __future__ import annotations

from ..config import settings


def select_device(pref: str | None = None) -> str:
    choice = (pref or settings.device or "auto").lower()
    if choice in ("cpu", "cuda"):
        return choice  # explicit override is honored as-is
    # auto-detect
    try:
        import torch
        if torch.cuda.is_available():
            free_bytes, _total = torch.cuda.mem_get_info()
            if free_bytes / 1e9 >= settings.min_cuda_free_gb:
                return "cuda"
    except Exception:
        pass
    return "cpu"
