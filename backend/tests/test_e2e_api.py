"""End-to-end tests driving the full pipeline through the FastAPI app.

Uses the deterministic stub CLIP backend (set in conftest), so a generated
mixed-quality JPEG shoot runs scan → decode → CV + embeddings → score → persist
→ results/export entirely offline.
"""
import time

from fastapi.testclient import TestClient

from app.main import app


def test_health_reports_stub_backend():
    with TestClient(app) as client:
        h = client.get("/api/health").json()
        assert h["status"] == "ok"
        assert h["clip_backend"] == "stub"
        assert h["device"] == "cpu"


def test_full_pipeline_default_criteria(sample_shoot):
    with TestClient(app) as client:
        run_id = app.state.manager.run_sync(str(sample_shoot))
        prog = client.get(f"/api/runs/{run_id}").json()
        assert prog["status"] == "done"
        assert prog["processed"] == prog["total"] >= 5

        res = client.get(f"/api/runs/{run_id}/results").json()
        assert res["counts"]["total"] >= 5
        # every image carries a per-criterion breakdown and a 0-100 overall
        for im in res["images"]:
            assert 0.0 <= im["overall"] <= 100.0
            assert len(im["criteria"]) == 5          # 5 enabled default criteria
            assert im["thumb_url"].startswith("/api/thumbs/")

        # thumbnail endpoint serves bytes
        h = res["images"][0]["hash"]
        thumb = client.get(f"/api/thumbs/{h}")
        assert thumb.status_code == 200 and thumb.headers["content-type"] == "image/jpeg"


def test_determinism_across_two_runs(sample_shoot):
    with TestClient(app) as client:
        r1 = app.state.manager.run_sync(str(sample_shoot))
        r2 = app.state.manager.run_sync(str(sample_shoot))
        a = client.get(f"/api/runs/{r1}/results").json()
        b = client.get(f"/api/runs/{r2}/results").json()
        order_a = [(im["filename"], im["rank"]) for im in a["images"]]
        order_b = [(im["filename"], im["rank"]) for im in b["images"]]
        assert order_a == order_b


def test_technical_only_set_ranks_sharp_above_blurry(sample_shoot):
    """Create a technical-only criteria set via the API and verify CV ranking."""
    with TestClient(app) as client:
        doc = {
            "schema_version": 1,
            "name": "Technical only",
            "criteria": [
                {"id": "c-sharp", "name": "Sharpness", "type": "technical", "metric_key": "sharpness",
                 "params": {}, "enabled": True, "weight": 0.6, "direction": "higher",
                 "threshold": 0, "threshold_mode": "penalty",
                 "created_at": "2026-06-16T00:00:00Z", "updated_at": "2026-06-16T00:00:00Z"},
                {"id": "c-con", "name": "Contrast", "type": "technical", "metric_key": "contrast",
                 "params": {}, "enabled": True, "weight": 0.4, "direction": "higher",
                 "threshold": 0, "threshold_mode": "penalty",
                 "created_at": "2026-06-16T00:00:00Z", "updated_at": "2026-06-16T00:00:00Z"},
            ],
        }
        created = client.post("/api/criteria-sets?activate=true", json=doc)
        assert created.status_code == 200
        set_id = created.json()["id"]

        run_id = app.state.manager.run_sync(str(sample_shoot), set_id)
        res = client.get(f"/api/runs/{run_id}/results").json()
        ranks = {im["filename"]: im["rank"] for im in res["images"]}
        assert ranks["01_sharp.jpg"] is not None
        assert ranks["01_sharp.jpg"] < ranks["02_blurry.jpg"]


def test_export_csv_and_json(sample_shoot):
    with TestClient(app) as client:
        run_id = app.state.manager.run_sync(str(sample_shoot))
        csv = client.get(f"/api/runs/{run_id}/export?format=csv")
        assert csv.status_code == 200
        assert "filename" in csv.text and "overall" in csv.text

        js = client.get(f"/api/runs/{run_id}/export?format=json&shortlist_only=true").json()
        assert "images" in js and all(im["shortlisted"] for im in js["images"])


def test_threaded_start_run_reaches_done(sample_shoot):
    with TestClient(app) as client:
        run_id = client.post("/api/runs", json={"folder_path": str(sample_shoot)}).json()["run_id"]
        deadline = time.time() + 30
        prog = {}
        while time.time() < deadline:
            prog = client.get(f"/api/runs/{run_id}").json()
            if prog["done"]:
                break
            time.sleep(0.15)
        assert prog.get("status") == "done"


def test_start_run_rejects_bad_folder():
    with TestClient(app) as client:
        r = client.post("/api/runs", json={"folder_path": "C:/nonexistent/path/xyz"})
        assert r.status_code == 400


def test_rescore_reflects_edited_active_criteria(sample_shoot):
    """Editing the active criteria then re-ranking must change the result (bug fix)."""
    with TestClient(app) as client:
        orig_active = client.get("/api/criteria-sets/active").json()["id"]
        run_id = app.state.manager.run_sync(str(sample_shoot))   # default criteria
        before = client.get(f"/api/runs/{run_id}/results").json()
        before_overall = {im["filename"]: im["overall"] for im in before["images"]}

        # switch the active set to a single contrast-only criterion
        doc = {
            "schema_version": 1, "name": "Contrast only",
            "criteria": [{
                "id": "c-con", "name": "Contrast", "type": "technical", "metric_key": "contrast",
                "params": {}, "enabled": True, "weight": 1.0, "direction": "higher",
                "threshold": 0, "threshold_mode": "penalty",
                "created_at": "2026-06-16T00:00:00Z", "updated_at": "2026-06-16T00:00:00Z",
            }],
        }
        client.post("/api/criteria-sets?activate=true", json=doc)

        # instant re-rank of the EXISTING run with the now-active criteria
        after = client.post(f"/api/runs/{run_id}/rescore").json()
        after_overall = {im["filename"]: im["overall"] for im in after["images"]}

        assert before_overall != after_overall                       # results actually changed
        assert all(len(im["criteria"]) == 1 and im["criteria"][0]["name"] == "Contrast"
                   for im in after["images"])                        # snapshot updated to new criteria

        client.post(f"/api/criteria-sets/{orig_active}/activate")    # restore for other tests
