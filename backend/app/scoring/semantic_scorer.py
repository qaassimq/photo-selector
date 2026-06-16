"""Open-vocabulary semantic scoring via OpenCLIP, with a deterministic fallback.

Two interchangeable backends implement the same interface:
  - ``OpenClipBackend``  — real OpenCLIP ViT-B/32 (plan §0.1). Lazy heavy imports.
  - ``StubBackend``      — reproducible pseudo-embeddings; NOT a real model. Used
                           for tests / graceful degradation when torch is absent
                           (see CLAUDE.md "Hardware adaptation").

Semantic score = cosine similarity of L2-normalized image/text embeddings, with
an optional contrasting negative prompt: ``cos(img,pos) - cos(img,neg)`` (§6.3).
"""
from __future__ import annotations

import hashlib
from typing import Optional, Protocol

import numpy as np

from ..config import settings
from ..criteria.schema import Criterion


class EmbeddingBackend(Protocol):
    name: str
    device: str
    model_tag: str

    def encode_images(self, images: list[np.ndarray]) -> np.ndarray: ...
    def encode_texts(self, prompts: list[str]) -> np.ndarray: ...


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(mat, axis=-1, keepdims=True)
    norm[norm == 0] = 1.0
    return mat / norm


# --------------------------------------------------------------------------- #
# Deterministic fallback backend
# --------------------------------------------------------------------------- #
class StubBackend:
    """Reproducible hash-seeded pseudo-embeddings. Deterministic, offline, fast.

    Cosine values are arbitrary but stable for identical inputs — sufficient to
    exercise the *mechanics* of the pipeline (normalization, weighting, ranking,
    caching) without the multi-GB weight download. It does not understand images.
    """

    name = "stub"

    def __init__(self, dim: int = 512, device: str = "cpu"):
        self.dim = dim
        self.device = device
        self.model_tag = "stub-deterministic"

    def _embed_seed(self, seed_bytes: bytes) -> np.ndarray:
        seed = int.from_bytes(hashlib.sha256(seed_bytes).digest()[:8], "little")
        rng = np.random.default_rng(seed)
        return rng.standard_normal(self.dim).astype(np.float32)

    def encode_images(self, images: list[np.ndarray]) -> np.ndarray:
        out = np.zeros((len(images), self.dim), dtype=np.float32)
        for i, img in enumerate(images):
            small = np.asarray(img)
            out[i] = self._embed_seed(small.tobytes()[:4096] + str(small.shape).encode())
        return _l2_normalize(out)

    def encode_texts(self, prompts: list[str]) -> np.ndarray:
        out = np.zeros((len(prompts), self.dim), dtype=np.float32)
        for i, p in enumerate(prompts):
            out[i] = self._embed_seed(("txt:" + p).encode("utf-8"))
        return _l2_normalize(out)


# --------------------------------------------------------------------------- #
# Real OpenCLIP backend (lazy heavy imports)
# --------------------------------------------------------------------------- #
class OpenClipBackend:
    name = "openclip"

    def __init__(self, model_name: str, pretrained: str, device: str, models_dir):
        import torch  # noqa: F401  (lazy)
        import open_clip

        self._torch = torch
        self.device = device
        self.model_tag = f"{model_name}/{pretrained}"
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained, cache_dir=str(models_dir)
        )
        self.model = self.model.to(device).eval()
        self.tokenizer = open_clip.get_tokenizer(model_name)

    def encode_images(self, images: list[np.ndarray]) -> np.ndarray:
        from PIL import Image

        torch = self._torch
        tensors = []
        for img in images:
            rgb = img[:, :, ::-1] if img.ndim == 3 else img  # BGR -> RGB
            pil = Image.fromarray(np.ascontiguousarray(rgb))
            tensors.append(self.preprocess(pil))
        batch = torch.stack(tensors).to(self.device)
        with torch.no_grad():
            feats = self.model.encode_image(batch)
            feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats.cpu().numpy().astype(np.float32)

    def encode_texts(self, prompts: list[str]) -> np.ndarray:
        torch = self._torch
        templated = [settings.prompt_template.format(p) for p in prompts]
        tokens = self.tokenizer(templated).to(self.device)
        with torch.no_grad():
            feats = self.model.encode_text(tokens)
            feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats.cpu().numpy().astype(np.float32)


# --------------------------------------------------------------------------- #
# Factory + scoring helpers
# --------------------------------------------------------------------------- #
def _openclip_available() -> bool:
    try:
        import torch  # noqa: F401
        import open_clip  # noqa: F401
        return True
    except Exception:
        return False


def get_backend(device: Optional[str] = None) -> EmbeddingBackend:
    """Select a backend per PSEL_CLIP_BACKEND (auto|openclip|stub)."""
    from ..jobs.device import select_device

    dev = device or select_device(settings.device)
    choice = settings.clip_backend.lower()
    if choice == "stub":
        return StubBackend(dim=settings.embed_dim, device=dev)
    if choice == "openclip" or (choice == "auto" and _openclip_available()):
        try:
            settings.models_dir.mkdir(parents=True, exist_ok=True)
            return OpenClipBackend(settings.clip_model, settings.clip_pretrained, dev, settings.models_dir)
        except Exception:
            if choice == "openclip":
                raise
    return StubBackend(dim=settings.embed_dim, device=dev)


def encode_prompts(criteria: list[Criterion], backend: EmbeddingBackend) -> dict[str, np.ndarray]:
    """Encode every unique prompt (pos + neg) once; return text -> embedding."""
    unique: list[str] = []
    seen: set[str] = set()
    for c in criteria:
        if c.type != "semantic":
            continue
        for p in (c.prompt_pos, c.prompt_neg):
            if p and p not in seen:
                seen.add(p)
                unique.append(p)
    if not unique:
        return {}
    embs = backend.encode_texts(unique)
    return {p: embs[i] for i, p in enumerate(unique)}


def semantic_raw(e_img: np.ndarray, criterion: Criterion, prompt_cache: dict[str, np.ndarray]) -> float:
    """cos(img,pos) or cos(img,pos) - cos(img,neg) (plan §6.3)."""
    e_pos = prompt_cache[criterion.prompt_pos]
    raw = float(np.dot(e_img, e_pos))
    if criterion.uses_negative:
        e_neg = prompt_cache[criterion.prompt_neg]
        raw -= float(np.dot(e_img, e_neg))
    return raw
