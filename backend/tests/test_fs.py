"""Tests for the folder-picker filesystem listing (native dialog is interactive → not tested)."""
import os

from fastapi.testclient import TestClient

from app.fs.browser import list_dir
from app.main import app


def test_list_dir_returns_subfolders(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    (tmp_path / "note.txt").write_text("x")          # files excluded
    (tmp_path / ".hidden").mkdir()                    # dotfolders excluded
    out = list_dir(str(tmp_path))
    names = {e["name"] for e in out["entries"]}
    assert names == {"a", "b"}
    assert out["is_root"] is False
    assert out["parent"] == str(tmp_path.parent)


def test_list_dir_root_lists_drives_on_windows():
    out = list_dir(None)
    if os.name == "nt":
        assert out["is_root"] is True
        assert any(d["path"].endswith(":\\") for d in out["drives"])
    else:
        assert "entries" in out


def test_fs_list_endpoint(tmp_path):
    (tmp_path / "shoot1").mkdir()
    with TestClient(app) as client:
        r = client.get("/api/fs/list", params={"path": str(tmp_path)})
        assert r.status_code == 200
        assert "shoot1" in {e["name"] for e in r.json()["entries"]}

        # root listing (no path)
        root = client.get("/api/fs/list").json()
        assert "drives" in root and "entries" in root


def test_fs_list_rejects_nonexistent_path():
    with TestClient(app) as client:
        r = client.get("/api/fs/list", params={"path": "C:/no/such/dir/xyz123"})
        assert r.status_code == 400
