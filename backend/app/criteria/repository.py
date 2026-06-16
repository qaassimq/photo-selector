"""CRUD + persistence for criteria sets (plan §5.4, §5.5).

The backend is the validation authority: the UI edits a working copy and sends
the whole document via PUT; this layer validates and persists it. The active set
survives between runs; first-run seeding is idempotent on table emptiness.
"""
from __future__ import annotations

import json
import uuid
from typing import Optional

from ..persistence.db import Database
from .defaults import default_criteria_set
from .schema import CriteriaSet, migrate_document, now_iso


def _new_set_id() -> str:
    return "set-" + uuid.uuid4().hex[:10]


class CriteriaRepository:
    def __init__(self, db: Database):
        self.db = db

    # --- seeding -----------------------------------------------------------
    def seed_if_empty(self) -> None:
        row = self.db.conn.execute("SELECT COUNT(*) AS n FROM criteria_sets").fetchone()
        if row["n"] == 0:
            self.create_set(default_criteria_set(), active=True)

    # --- reads -------------------------------------------------------------
    def list_sets(self) -> list[dict]:
        rows = self.db.conn.execute(
            "SELECT id, name, active, updated_at FROM criteria_sets ORDER BY updated_at DESC"
        ).fetchall()
        return [dict(r) for r in rows]

    def get_set(self, set_id: str) -> Optional[tuple[str, CriteriaSet, bool]]:
        row = self.db.conn.execute(
            "SELECT id, name, criteria_json, active FROM criteria_sets WHERE id = ?", (set_id,)
        ).fetchone()
        if row is None:
            return None
        doc = migrate_document(json.loads(row["criteria_json"]))
        return row["id"], CriteriaSet.model_validate(doc), bool(row["active"])

    def get_active(self) -> tuple[str, CriteriaSet]:
        self.seed_if_empty()
        row = self.db.conn.execute(
            "SELECT id, criteria_json FROM criteria_sets WHERE active = 1 LIMIT 1"
        ).fetchone()
        if row is None:  # no active flag set — fall back to most recent
            row = self.db.conn.execute(
                "SELECT id, criteria_json FROM criteria_sets ORDER BY updated_at DESC LIMIT 1"
            ).fetchone()
        doc = migrate_document(json.loads(row["criteria_json"]))
        return row["id"], CriteriaSet.model_validate(doc)

    # --- writes ------------------------------------------------------------
    def create_set(self, cset: CriteriaSet, *, active: bool = False, set_id: Optional[str] = None) -> str:
        sid = set_id or _new_set_id()
        payload = cset.model_dump(mode="json")
        with self.db.conn:
            if active:
                self.db.conn.execute("UPDATE criteria_sets SET active = 0")
            self.db.conn.execute(
                "INSERT INTO criteria_sets (id, name, criteria_json, active, updated_at) VALUES (?,?,?,?,?)",
                (sid, cset.name, json.dumps(payload), 1 if active else 0, now_iso()),
            )
        return sid

    def update_set(self, set_id: str, cset: CriteriaSet) -> CriteriaSet:
        """Full-document replace. Bumps updated_at on edited criteria handled by caller."""
        existing = self.get_set(set_id)
        if existing is None:
            raise KeyError(set_id)
        payload = cset.model_dump(mode="json")
        with self.db.conn:
            self.db.conn.execute(
                "UPDATE criteria_sets SET name = ?, criteria_json = ?, updated_at = ? WHERE id = ?",
                (cset.name, json.dumps(payload), now_iso(), set_id),
            )
        return cset

    def set_active(self, set_id: str) -> None:
        if self.get_set(set_id) is None:
            raise KeyError(set_id)
        with self.db.conn:
            self.db.conn.execute("UPDATE criteria_sets SET active = 0")
            self.db.conn.execute("UPDATE criteria_sets SET active = 1 WHERE id = ?", (set_id,))

    def delete_set(self, set_id: str) -> None:
        with self.db.conn:
            self.db.conn.execute("DELETE FROM criteria_sets WHERE id = ?", (set_id,))
