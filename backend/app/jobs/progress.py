"""Read run progress from the DB (used by the SSE progress endpoint)."""
from __future__ import annotations

from ..persistence.db import Database

TERMINAL = {"done", "error", "cancelled"}


def run_progress(db: Database, run_id: str) -> dict | None:
    row = db.conn.execute(
        "SELECT id, status, total, processed, message, started_at, finished_at "
        "FROM runs WHERE id = ?",
        (run_id,),
    ).fetchone()
    if row is None:
        return None
    d = dict(row)
    total = d.get("total") or 0
    d["pct"] = round(100.0 * (d.get("processed") or 0) / total, 1) if total else 0.0
    d["done"] = d["status"] in TERMINAL
    return d
