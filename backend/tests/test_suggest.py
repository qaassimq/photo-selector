"""Tests for AI criteria suggestion (stub backend → deterministic mechanics)."""
import io

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app
from app.suggest.suggester import CANDIDATE_LIBRARY, suggest_from_image


def _img(seed=0):
    rng = np.random.default_rng(seed)
    return (rng.random((128, 128, 3)) * 255).astype(np.uint8)


def test_suggest_returns_semantic_and_technical():
    out = suggest_from_image(_img(), top_k=6)
    assert out["backend"] == "stub"
    assert len(out["semantic"]) == 6
    assert {t["name"] for t in out["technical"]} == {"Sharpness", "Exposure", "Contrast"}
    # each semantic suggestion is shaped like an addable criterion
    s = out["semantic"][0]
    assert s["type"] == "semantic" and s["prompt_pos"] and "confidence" in s


def test_suggest_dedups_existing():
    # exclude the first 5 library prompts by name → they must not be suggested
    existing = {CANDIDATE_LIBRARY[i]["name"] for i in range(5)}
    out = suggest_from_image(_img(), existing_names=existing, top_k=6)
    suggested = {s["name"] for s in out["semantic"]}
    assert suggested.isdisjoint(existing)


def test_suggest_topk_respected():
    assert len(suggest_from_image(_img(), top_k=3)["semantic"]) == 3
    assert len(suggest_from_image(_img(), top_k=10)["semantic"]) == 10


def test_suggest_deterministic_with_stub():
    a = suggest_from_image(_img(7), top_k=6)
    b = suggest_from_image(_img(7), top_k=6)
    assert [s["name"] for s in a["semantic"]] == [s["name"] for s in b["semantic"]]


def test_suggest_endpoint_with_uploaded_jpeg():
    # build a JPEG in memory
    buf = io.BytesIO()
    Image.fromarray(_img(3)).save(buf, format="JPEG")
    buf.seek(0)
    with TestClient(app) as client:
        r = client.post(
            "/api/suggest-criteria?top_k=5",
            files={"file": ("sample.jpg", buf, "image/jpeg")},
        )
        assert r.status_code == 200
        data = r.json()
        assert len(data["semantic"]) == 5
        assert data["technical"]
        # suggested semantic names should not collide with the active set's names
        active = client.get("/api/criteria-sets/active").json()["document"]
        active_names = {c["name"].lower() for c in active["criteria"]}
        assert {s["name"].lower() for s in data["semantic"]}.isdisjoint(active_names)


def test_suggest_endpoint_rejects_garbage():
    with TestClient(app) as client:
        r = client.post(
            "/api/suggest-criteria",
            files={"file": ("bad.jpg", io.BytesIO(b"not an image"), "image/jpeg")},
        )
        assert r.status_code == 400
