"""Run lifecycle + the end-to-end scoring pipeline (plan §3, §6.6, §9.1).

ingest → decode/preview → CV metrics + EXIF + thumbnail → (chunked) CLIP image
embeddings → engine.score → persist results/scores. Artifacts are cached in the
``images`` table keyed by file hash, so unchanged files reuse cached CV metrics
and embeddings on re-runs, and a pure re-rank (weights/thresholds) needs no
decode or inference.
"""
from __future__ import annotations

import json
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np

from ..config import settings
from ..criteria.repository import CriteriaRepository
from ..criteria.schema import CriteriaSet
from ..persistence.db import Database
from ..ingest.scanner import scan_folder, FileRef
from ..decode.decoder import decode_preview, DecodeError
from ..decode.thumbnail import make_thumbnail
from ..meta.exif import read_exif
from ..scoring.cv_scorers import compute_cv_metrics
from ..scoring.engine import ImageArtifact, score_images
from ..scoring.semantic_scorer import encode_prompts, get_backend
from .device import select_device


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _new_run_id() -> str:
    return "run-" + uuid.uuid4().hex[:12]


class JobManager:
    def __init__(self, db: Database):
        self.db = db
        self.repo = CriteriaRepository(db)
        self._cancel: set[str] = set()
        self._threads: dict[str, threading.Thread] = {}

    # --- public API --------------------------------------------------------
    def start_run(self, folder_path: str, criteria_set_id: Optional[str] = None) -> str:
        if not Path(folder_path).is_dir():
            raise NotADirectoryError(folder_path)
        sid, cset = self._resolve_set(criteria_set_id)
        run_id = _new_run_id()
        device = select_device(settings.device)
        with self.db.conn:
            self.db.conn.execute(
                "INSERT INTO runs (id, folder_path, started_at, model_tag, device, status, "
                "total, processed, criteria_json) VALUES (?,?,?,?,?,?,?,?,?)",
                (run_id, folder_path, _now(), f"{settings.clip_model}/{settings.clip_pretrained}",
                 device, "pending", 0, 0, json.dumps(cset.model_dump(mode="json"))),
            )
        t = threading.Thread(target=self._safe_execute, args=(run_id, folder_path, cset, device), daemon=True)
        self._threads[run_id] = t
        t.start()
        return run_id

    def run_sync(self, folder_path: str, criteria_set_id: Optional[str] = None) -> str:
        """Run the pipeline synchronously (used by tests for determinism)."""
        sid, cset = self._resolve_set(criteria_set_id)
        run_id = _new_run_id()
        device = select_device(settings.device)
        with self.db.conn:
            self.db.conn.execute(
                "INSERT INTO runs (id, folder_path, started_at, model_tag, device, status, "
                "total, processed, criteria_json) VALUES (?,?,?,?,?,?,?,?,?)",
                (run_id, folder_path, _now(), f"{settings.clip_model}/{settings.clip_pretrained}",
                 device, "pending", 0, 0, json.dumps(cset.model_dump(mode="json"))),
            )
        self._execute(run_id, folder_path, cset, device)
        return run_id

    def cancel(self, run_id: str) -> None:
        self._cancel.add(run_id)

    def rescore(self, run_id: str, criteria_set_id: Optional[str] = None) -> None:
        """Instant re-rank with the CURRENT criteria (§6.9) — no folder rescan.

        Re-applies the active (or given) criteria set over the run's cached CV
        metrics + image embeddings, then updates the run's snapshot to the
        criteria actually applied. This is what makes editing weights/thresholds/
        prompts and re-ranking change the result.
        """
        exists = self.db.conn.execute("SELECT 1 FROM runs WHERE id = ?", (run_id,)).fetchone()
        if exists is None:
            raise KeyError(run_id)
        _sid, cset = self._resolve_set(criteria_set_id)   # active set when None
        with self.db.conn:
            self.db.conn.execute(
                "UPDATE runs SET criteria_json = ? WHERE id = ?",
                (json.dumps(cset.model_dump(mode="json")), run_id),
            )
        self._score_from_cache(run_id, cset)

    # --- internals ---------------------------------------------------------
    def _resolve_set(self, criteria_set_id: Optional[str]) -> tuple[str, CriteriaSet]:
        if criteria_set_id is None:
            return self.repo.get_active()
        got = self.repo.get_set(criteria_set_id)
        if got is None:
            raise KeyError(criteria_set_id)
        return got[0], got[1]

    def _update(self, run_id: str, **fields) -> None:
        if not fields:
            return
        cols = ", ".join(f"{k} = ?" for k in fields)
        with self.db.conn:
            self.db.conn.execute(f"UPDATE runs SET {cols} WHERE id = ?", (*fields.values(), run_id))

    def _safe_execute(self, run_id, folder, cset, device):
        try:
            self._execute(run_id, folder, cset, device)
        except Exception as exc:  # noqa: BLE001
            self._update(run_id, status="error", message=str(exc), finished_at=_now())

    def _get_image_by_hash(self, h: str):
        return self.db.conn.execute("SELECT * FROM images WHERE hash = ?", (h,)).fetchone()

    def _upsert_image(self, ref: FileRef, cv: dict, exif: dict, thumb: str, w: int, hgt: int) -> int:
        existing = self._get_image_by_hash(ref.hash)
        with self.db.conn:
            if existing is None:
                cur = self.db.conn.execute(
                    "INSERT INTO images (hash, path, ext, width, height, exif_json, thumb_path, cv_json) "
                    "VALUES (?,?,?,?,?,?,?,?)",
                    (ref.hash, ref.path, ref.ext, w, hgt, json.dumps(exif), thumb, json.dumps(cv)),
                )
                return cur.lastrowid
            self.db.conn.execute(
                "UPDATE images SET path=?, cv_json=?, exif_json=?, thumb_path=?, width=?, height=? WHERE id=?",
                (ref.path, json.dumps(cv), json.dumps(exif), thumb, w, hgt, existing["id"]),
            )
            return existing["id"]

    def _execute(self, run_id: str, folder: str, cset: CriteriaSet, device: str) -> None:
        crits = cset.enabled
        needs_emb = any(c.type == "semantic" for c in crits)

        self._update(run_id, status="scanning")
        refs = scan_folder(folder)
        self._update(run_id, total=len(refs), status="scoring")

        backend = get_backend(device) if needs_emb else None
        prompt_cache = encode_prompts(crits, backend) if needs_emb else {}

        artifacts: list[ImageArtifact] = []
        pending: list[tuple[ImageArtifact, np.ndarray, str]] = []

        def flush() -> None:
            if not pending:
                return
            embs = backend.encode_images([p for _, p, _ in pending])
            settings.embeddings_dir.mkdir(parents=True, exist_ok=True)
            for (art, _prev, h), emb in zip(pending, embs):
                np.save(settings.embeddings_dir / f"{h}.npy", emb)
                self._update_embed_path(art.image_id, str(settings.embeddings_dir / f"{h}.npy"))
                art.embedding = emb
            pending.clear()

        for i, ref in enumerate(refs):
            if run_id in self._cancel:
                self._update(run_id, status="cancelled", finished_at=_now(), message="cancelled by user")
                self._cancel.discard(run_id)
                return

            row = self._get_image_by_hash(ref.hash)
            cached_ok = row is not None and row["cv_json"] and (not needs_emb or row["embed_path"])
            if cached_ok:
                cv = json.loads(row["cv_json"])
                exif = json.loads(row["exif_json"]) if row["exif_json"] else {}
                emb = np.load(row["embed_path"]) if needs_emb and row["embed_path"] else None
                art = ImageArtifact(row["id"], Path(ref.path).name, cv, emb, exif.get("datetime_original"))
                artifacts.append(art)
            else:
                try:
                    preview = decode_preview(ref)
                except DecodeError:
                    self._update(run_id, processed=i + 1, message=f"skipped unreadable {Path(ref.path).name}")
                    continue
                cv = compute_cv_metrics(preview)
                exif = read_exif(ref.path)
                thumb = make_thumbnail(preview, ref.hash)
                hgt, w = preview.shape[:2]
                image_id = self._upsert_image(ref, cv, exif, thumb, w, hgt)
                art = ImageArtifact(image_id, Path(ref.path).name, cv, None, exif.get("datetime_original"))
                artifacts.append(art)
                if needs_emb:
                    if row is not None and row["embed_path"]:
                        art.embedding = np.load(row["embed_path"])
                    else:
                        pending.append((art, preview, ref.hash))
                        if len(pending) >= settings.batch_size:
                            flush()
            self._update(run_id, processed=i + 1)

        flush()

        if not artifacts:
            self._update(run_id, status="done", finished_at=_now(), message="no supported images found")
            return

        result = score_images(artifacts, crits, prompt_cache=prompt_cache)
        self._persist(run_id, result, crits)
        self._update(run_id, status="done", finished_at=_now(),
                     message=f"{len(result.shortlist)} shortlisted of {len(artifacts)}")

    def _update_embed_path(self, image_id: int, path: str) -> None:
        with self.db.conn:
            self.db.conn.execute("UPDATE images SET embed_path = ? WHERE id = ?", (path, image_id))

    def _persist(self, run_id: str, result, crits) -> None:
        mode_by_id = {c.id: c.threshold_mode for c in crits}
        with self.db.conn:
            self.db.conn.execute("DELETE FROM results WHERE run_id = ?", (run_id,))
            self.db.conn.execute("DELETE FROM scores WHERE run_id = ?", (run_id,))
            for si in result.all:
                for cid, cell in si.breakdown.items():
                    cell_gated = 1 if (cell.triggered and mode_by_id.get(cid) == "gate") else 0
                    self.db.conn.execute(
                        "INSERT INTO results (run_id, image_id, criterion_id, raw_value, sub_score, "
                        "effective_sub, triggered, gated) VALUES (?,?,?,?,?,?,?,?)",
                        (run_id, si.image_id, cid, cell.raw, cell.sub, cell.effective_sub,
                         1 if cell.triggered else 0, cell_gated),
                    )
                self.db.conn.execute(
                    "INSERT INTO scores (run_id, image_id, overall, shortlisted, gated, rank) "
                    "VALUES (?,?,?,?,?,?)",
                    (run_id, si.image_id, si.overall, 1 if si.shortlisted else 0,
                     1 if si.gated else 0, si.rank),
                )

    def _score_from_cache(self, run_id: str, cset: CriteriaSet) -> None:
        """Re-score a finished run from cached cv/embeddings.

        Self-healing: if the new criteria need semantic embeddings that an image
        doesn't have cached yet (e.g. the first semantic criterion is added to a
        previously technical-only run, or a cache file was deleted), the missing
        embeddings are computed by decoding the source — no full folder rescan.
        Images whose source file is gone are skipped.
        """
        crits = cset.enabled
        needs_emb = any(c.type == "semantic" for c in crits)
        rows = self.db.conn.execute(
            "SELECT DISTINCT image_id FROM results WHERE run_id = ?", (run_id,)
        ).fetchall()
        ids = [r["image_id"] for r in rows] or [
            r["image_id"] for r in self.db.conn.execute(
                "SELECT image_id FROM scores WHERE run_id = ?", (run_id,)).fetchall()
        ]
        backend = get_backend() if needs_emb else None

        artifacts = []
        pending: list[tuple[ImageArtifact, str, str]] = []   # (artifact, source path, hash)
        for image_id in ids:
            img = self.db.conn.execute("SELECT * FROM images WHERE id = ?", (image_id,)).fetchone()
            if img is None or not img["cv_json"]:
                continue
            cv = json.loads(img["cv_json"])
            exif = json.loads(img["exif_json"]) if img["exif_json"] else {}
            emb = None
            if needs_emb and img["embed_path"] and Path(img["embed_path"]).exists():
                emb = np.load(img["embed_path"])
            art = ImageArtifact(image_id, Path(img["path"]).name, cv, emb, exif.get("datetime_original"))
            artifacts.append(art)
            if needs_emb and emb is None:
                pending.append((art, img["path"], img["hash"]))

        if pending:
            self._embed_missing(pending, backend)

        if needs_emb:  # drop images whose embedding couldn't be (re)built
            artifacts = [a for a in artifacts if a.embedding is not None]

        prompt_cache = encode_prompts(crits, backend) if needs_emb else {}
        result = score_images(artifacts, crits, prompt_cache=prompt_cache)
        self._persist(run_id, result, crits)

    def _embed_missing(self, pending: list[tuple], backend) -> None:
        """Decode + embed images that lack a cached embedding, in batches."""
        from ..ingest.scanner import FileRef

        settings.embeddings_dir.mkdir(parents=True, exist_ok=True)
        buf: list[tuple] = []   # (artifact, hash, preview)

        def flush() -> None:
            if not buf:
                return
            embs = backend.encode_images([p for _, _, p in buf])
            for (art, h, _), emb in zip(buf, embs):
                np.save(settings.embeddings_dir / f"{h}.npy", emb)
                self._update_embed_path(art.image_id, str(settings.embeddings_dir / f"{h}.npy"))
                art.embedding = emb
            buf.clear()

        for art, path, h in pending:
            try:
                ref = FileRef(path=path, hash=h, ext=Path(path).suffix.lower(), size=0)
                preview = decode_preview(ref)
            except Exception:
                continue   # source missing/unreadable → leave embedding None (skipped upstream)
            buf.append((art, h, preview))
            if len(buf) >= settings.batch_size:
                flush()
        flush()
