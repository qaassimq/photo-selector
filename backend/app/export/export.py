"""Assemble run results from the DB and export them (plan §4 results, §9.1 export).

``load_run_results`` rebuilds the per-image §6.8 breakdown objects from the
persisted ``results``/``scores`` rows plus the run's criteria snapshot — no
re-scoring. Used by the results API and the CSV/JSON exporters.
"""
from __future__ import annotations

import csv
import io
import json
from typing import Optional

from ..criteria.schema import CriteriaSet
from ..persistence.db import Database
from ..scoring.cv_scorers import exposure_detail


def load_run_meta(db: Database, run_id: str) -> Optional[dict]:
    row = db.conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
    return dict(row) if row else None


def load_run_results(db: Database, run_id: str, *, include_gated: bool = True) -> Optional[dict]:
    run = load_run_meta(db, run_id)
    if run is None:
        return None
    cset = CriteriaSet.model_validate(json.loads(run["criteria_json"]))
    by_id = {c.id: c for c in cset.criteria}
    # Normalized weight shares over the enabled criteria — mirrors ranker.combine
    # so the UI breakdown shows the same weight the score was actually built from.
    wsum = sum(c.weight for c in cset.criteria if c.enabled) or 1.0

    score_rows = db.conn.execute(
        "SELECT s.image_id, s.overall, s.shortlisted, s.gated, s.rank, "
        "       i.path, i.thumb_path, i.hash, i.exif_json, i.cv_json, i.width, i.height "
        "FROM scores s JOIN images i ON i.id = s.image_id "
        "WHERE s.run_id = ? ORDER BY (s.rank IS NULL), s.rank ASC, s.overall DESC",
        (run_id,),
    ).fetchall()

    images = []
    for s in score_rows:
        if not include_gated and s["gated"]:
            continue
        cv = json.loads(s["cv_json"]) if s["cv_json"] else {}
        result_rows = db.conn.execute(
            "SELECT criterion_id, raw_value, sub_score, effective_sub, triggered, gated "
            "FROM results WHERE run_id = ? AND image_id = ?",
            (run_id, s["image_id"]),
        ).fetchall()
        cells = []
        for r in result_rows:
            c = by_id.get(r["criterion_id"])
            if c is None:
                continue
            entry = {
                "criterion_id": c.id,
                "name": c.name,
                "type": c.type,
                "raw": round(r["raw_value"], 4) if r["raw_value"] is not None else None,
                "sub": round(r["sub_score"], 2) if r["sub_score"] is not None else None,
                "effective_sub": round(r["effective_sub"], 2) if r["effective_sub"] is not None else None,
                "weight_norm": round(c.weight / wsum, 4) if c.enabled else 0.0,
                "threshold": c.threshold,
                "threshold_mode": c.threshold_mode,
                "triggered": bool(r["triggered"]),
                "higher_is_better": c.higher_is_better,
            }
            if c.type == "technical":
                entry["metric_key"] = c.metric_key
                if c.metric_key == "exposure" and cv:
                    entry["detail"] = exposure_detail(cv, c.params)
            else:
                entry["prompt_pos"] = c.prompt_pos
                entry["prompt_neg"] = c.prompt_neg
            cells.append(entry)
        images.append({
            "image_id": s["image_id"],
            "filename": s["path"].replace("\\", "/").rsplit("/", 1)[-1],
            "path": s["path"],
            "hash": s["hash"],
            "thumb_url": f"/api/thumbs/{s['hash']}",
            "width": s["width"],
            "height": s["height"],
            "overall": round(s["overall"], 2),
            "rank": s["rank"],
            "shortlisted": bool(s["shortlisted"]),
            "gated": bool(s["gated"]),
            "criteria": cells,
        })

    return {
        "run_id": run_id,
        "status": run["status"],
        "folder_path": run["folder_path"],
        "criteria": cset.model_dump(mode="json"),
        "counts": {
            "total": len(images),
            "shortlisted": sum(1 for im in images if im["shortlisted"]),
            "gated": sum(1 for im in images if im["gated"]),
        },
        "images": images,
    }


def export_csv(db: Database, run_id: str, *, shortlist_only: bool = False) -> str:
    data = load_run_results(db, run_id)
    if data is None:
        raise KeyError(run_id)
    crit_names = [c["name"] for c in data["criteria"]["criteria"] if c["enabled"]]
    crit_ids = [c["id"] for c in data["criteria"]["criteria"] if c["enabled"]]
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["rank", "filename", "overall", "shortlisted", "gated", *crit_names])
    for im in data["images"]:
        if shortlist_only and not im["shortlisted"]:
            continue
        cell_by_id = {c["criterion_id"]: c for c in im["criteria"]}
        sub_vals = [cell_by_id.get(cid, {}).get("effective_sub", "") for cid in crit_ids]
        w.writerow([im["rank"], im["filename"], im["overall"], im["shortlisted"], im["gated"], *sub_vals])
    return buf.getvalue()


def export_json(db: Database, run_id: str, *, shortlist_only: bool = False) -> dict:
    data = load_run_results(db, run_id)
    if data is None:
        raise KeyError(run_id)
    if shortlist_only:
        data = dict(data)
        imgs = [im for im in data["images"] if im["shortlisted"]]
        data["images"] = imgs
        # Keep counts consistent with the filtered payload (shortlisted are never gated).
        data["counts"] = {
            "total": len(imgs),
            "shortlisted": len(imgs),
            "gated": 0,
        }
    return data
