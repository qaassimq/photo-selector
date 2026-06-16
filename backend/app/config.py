"""Central configuration and filesystem paths.

All tunables that the plan pins live here so the rest of the code reads one
source of truth. Values can be overridden with ``PSEL_*`` environment variables.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# Repo layout: this file is backend/app/config.py
BACKEND_DIR = Path(__file__).resolve().parent.parent          # .../backend
REPO_DIR = BACKEND_DIR.parent                                  # .../photo-selector


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass
class Settings:
    # --- paths -------------------------------------------------------------
    data_dir: Path = field(default_factory=lambda: Path(_env("PSEL_DATA_DIR", str(REPO_DIR / "data"))))
    cache_dir: Path = field(default_factory=lambda: Path(_env("PSEL_CACHE_DIR", str(BACKEND_DIR / "cache"))))
    models_dir: Path = field(default_factory=lambda: Path(_env("PSEL_MODELS_DIR", str(BACKEND_DIR / "models"))))
    frontend_dist: Path = field(default_factory=lambda: Path(_env("PSEL_FRONTEND_DIST", str(REPO_DIR / "frontend" / "dist"))))

    # --- model / device ----------------------------------------------------
    # Primary semantic model (plan §0.1). On the 3070, install the CUDA torch
    # build; on the dev MX350 box we run CPU.
    clip_model: str = field(default_factory=lambda: _env("PSEL_CLIP_MODEL", "ViT-B-32"))
    clip_pretrained: str = field(default_factory=lambda: _env("PSEL_CLIP_PRETRAINED", "laion2b_s34b_b79k"))
    # backend: "auto" (real open_clip if importable, else stub), "openclip", or "stub"
    clip_backend: str = field(default_factory=lambda: _env("PSEL_CLIP_BACKEND", "auto"))
    device: str = field(default_factory=lambda: _env("PSEL_DEVICE", "auto"))  # auto|cpu|cuda
    embed_dim: int = 512                       # ViT-B/32 embedding dimension
    batch_size: int = int(_env("PSEL_BATCH_SIZE", "32"))
    min_cuda_free_gb: float = 6.0              # plan §0.6 device selection threshold

    # --- pipeline ----------------------------------------------------------
    preview_long_edge: int = 1024              # plan §0.2 CV metrics on ~1024px preview
    thumb_long_edge: int = 320
    supported_jpeg: tuple = (".jpg", ".jpeg", ".png", ".webp")
    supported_raw: tuple = (".cr2", ".cr3", ".nef", ".arw", ".raf", ".dng")

    # --- scoring constants (plan §0.3 / §6) --------------------------------
    cos_lo: float = 0.15                       # positive-only cosine calibration window
    cos_hi: float = 0.40
    margin_lo: float = -0.1                    # pos-minus-neg margin window
    margin_hi: float = 0.2
    pct_low: float = 5.0                       # robust percentile normalization
    pct_high: float = 95.0
    penalty_factor: float = 0.5               # threshold_mode == "penalty"
    prompt_template: str = "a photo of {}"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "app.sqlite"

    @property
    def thumbs_dir(self) -> Path:
        return self.cache_dir / "thumbs"

    @property
    def embeddings_dir(self) -> Path:
        return self.cache_dir / "embeddings"

    def ensure_dirs(self) -> None:
        for d in (self.data_dir, self.cache_dir, self.models_dir, self.thumbs_dir, self.embeddings_dir):
            d.mkdir(parents=True, exist_ok=True)

    @property
    def supported_exts(self) -> tuple:
        return tuple(self.supported_jpeg) + tuple(self.supported_raw)


settings = Settings()
