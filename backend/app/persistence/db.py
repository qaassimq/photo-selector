"""SQLite connection management, schema creation, and lightweight migrations.

The DB is the system of record (plan §0.5). Tables:
  runs           — one row per scoring run (snapshots the criteria it used)
  images         — hash-keyed artifact cache (cv metrics + embedding path), shared across runs
  results        — one row per (run, image, criterion): raw + sub + effective + gated
  scores         — one row per (run, image): overall, shortlisted, rank
  criteria_sets  — persisted criteria profiles (one flagged active)
"""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Optional

SCHEMA_VERSION = 1

_SCHEMA = """
CREATE TABLE IF NOT EXISTS criteria_sets (
    id          TEXT PRIMARY KEY,
    name        TEXT NOT NULL,
    criteria_json TEXT NOT NULL,
    active      INTEGER NOT NULL DEFAULT 0,
    updated_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS runs (
    id          TEXT PRIMARY KEY,
    folder_path TEXT NOT NULL,
    started_at  TEXT NOT NULL,
    finished_at TEXT,
    model_tag   TEXT,
    device      TEXT,
    status      TEXT NOT NULL DEFAULT 'pending',   -- pending|scanning|scoring|done|error|cancelled
    total       INTEGER NOT NULL DEFAULT 0,
    processed   INTEGER NOT NULL DEFAULT 0,
    message     TEXT,
    criteria_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS images (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    hash        TEXT UNIQUE NOT NULL,
    path        TEXT NOT NULL,
    ext         TEXT NOT NULL,
    width       INTEGER,
    height      INTEGER,
    exif_json   TEXT,
    thumb_path  TEXT,
    cv_json     TEXT,                               -- cached classical-CV metrics dict
    embed_path  TEXT                                -- cached CLIP image embedding (.npy)
);

CREATE TABLE IF NOT EXISTS results (
    run_id        TEXT NOT NULL,
    image_id      INTEGER NOT NULL,
    criterion_id  TEXT NOT NULL,
    raw_value     REAL,
    sub_score     REAL,
    effective_sub REAL,
    triggered     INTEGER NOT NULL DEFAULT 0,
    gated         INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (run_id, image_id, criterion_id)
);

CREATE TABLE IF NOT EXISTS scores (
    run_id      TEXT NOT NULL,
    image_id    INTEGER NOT NULL,
    overall     REAL NOT NULL,
    shortlisted INTEGER NOT NULL DEFAULT 0,
    gated       INTEGER NOT NULL DEFAULT 0,
    rank        INTEGER,
    PRIMARY KEY (run_id, image_id)
);

CREATE INDEX IF NOT EXISTS idx_scores_run ON scores(run_id, rank);
CREATE INDEX IF NOT EXISTS idx_results_run_img ON results(run_id, image_id);
"""


class Database:
    """Thin wrapper around a single SQLite file."""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn: Optional[sqlite3.Connection] = None

    @property
    def conn(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
        return self._conn

    def init(self) -> "Database":
        cur = self.conn
        cur.executescript(_SCHEMA)
        self._migrate()
        cur.commit()
        return self

    def _migrate(self) -> None:
        cur = self.conn
        current = cur.execute("PRAGMA user_version;").fetchone()[0]
        # Migration ladder: bump user_version as the schema evolves.
        if current < SCHEMA_VERSION:
            cur.execute(f"PRAGMA user_version = {SCHEMA_VERSION};")

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None


def connect(path: Path | str) -> Database:
    return Database(path).init()
