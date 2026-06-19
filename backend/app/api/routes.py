"""REST + SSE endpoints (plan §9.1 API surface).

The frontend talks to the backend only through this router. All criteria
mutations are validated here (the backend is the validation authority).
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, File, HTTPException, Query, Request, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from sse_starlette.sse import EventSourceResponse

from ..config import settings
from ..criteria.io_json import export_set, import_document
from ..criteria.repository import CriteriaRepository
from ..criteria.schema import CriteriaSet
from ..criteria.templates import build_template, list_templates
from ..export.export import export_csv, export_json, load_run_meta, load_run_results
from ..ingest.scanner import scan_folder
from ..jobs.progress import run_progress
from .schemas import RunRequest, ScanPreviewRequest

router = APIRouter(prefix="/api")


def _db(request: Request):
    return request.app.state.db


def _repo(request: Request) -> CriteriaRepository:
    return CriteriaRepository(request.app.state.db)


def _manager(request: Request):
    return request.app.state.manager


# --- health ----------------------------------------------------------------
@router.get("/health")
def health(request: Request):
    from ..jobs.device import select_device
    from ..scoring.semantic_scorer import _openclip_available
    return {
        "status": "ok",
        "device": select_device(settings.device),
        "clip_backend": settings.clip_backend,
        "openclip_available": _openclip_available(),
        "model": f"{settings.clip_model}/{settings.clip_pretrained}",
    }


# --- criteria sets ----------------------------------------------------------
@router.get("/criteria-sets")
def list_sets(request: Request):
    repo = _repo(request)
    repo.seed_if_empty()
    return {"sets": repo.list_sets()}


@router.get("/criteria-sets/active")
def get_active(request: Request):
    sid, cset = _repo(request).get_active()
    return {"id": sid, "document": cset.model_dump(mode="json")}


# Event-type preset templates. Declared before the `/{set_id}` routes so the
# literal "templates" segment is not captured as a set id.
@router.get("/criteria-sets/templates")
def list_criteria_templates(request: Request):
    return {"templates": list_templates()}


@router.post("/criteria-sets/templates/{template_id}")
def create_from_template(
    request: Request,
    template_id: str,
    name: Optional[str] = Query(None),
    activate: bool = Query(False),
):
    try:
        cset = build_template(template_id, name)
    except KeyError:
        raise HTTPException(404, f"template not found: {template_id}")
    sid = _repo(request).create_set(cset, active=activate)
    return {"id": sid, "document": cset.model_dump(mode="json")}


@router.get("/criteria-sets/{set_id}")
def get_set(request: Request, set_id: str):
    got = _repo(request).get_set(set_id)
    if got is None:
        raise HTTPException(404, f"criteria set not found: {set_id}")
    sid, cset, active = got
    return {"id": sid, "active": active, "document": cset.model_dump(mode="json")}


@router.post("/criteria-sets")
def create_set(request: Request, document: CriteriaSet, activate: bool = Query(False)):
    sid = _repo(request).create_set(document, active=activate)
    return {"id": sid}


@router.put("/criteria-sets/{set_id}")
def update_set(request: Request, set_id: str, document: CriteriaSet):
    try:
        _repo(request).update_set(set_id, document)
    except KeyError:
        raise HTTPException(404, f"criteria set not found: {set_id}")
    return {"id": set_id, "document": document.model_dump(mode="json")}


@router.post("/criteria-sets/{set_id}/activate")
def activate_set(request: Request, set_id: str):
    try:
        _repo(request).set_active(set_id)
    except KeyError:
        raise HTTPException(404, f"criteria set not found: {set_id}")
    return {"id": set_id, "active": True}


@router.delete("/criteria-sets/{set_id}")
def delete_set(request: Request, set_id: str):
    _repo(request).delete_set(set_id)
    return {"deleted": set_id}


@router.get("/criteria-sets/{set_id}/export")
def export_set_route(request: Request, set_id: str):
    got = _repo(request).get_set(set_id)
    if got is None:
        raise HTTPException(404, f"criteria set not found: {set_id}")
    payload = export_set(got[1])
    return JSONResponse(
        payload,
        headers={"Content-Disposition": f'attachment; filename="criteria-{set_id}.json"'},
    )


@router.post("/criteria-sets/import")
async def import_set_route(request: Request, activate: bool = Query(False)):
    body = await request.json()
    doc = body.get("document", body)
    try:
        cset = import_document(doc)
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    sid = _repo(request).create_set(cset, active=activate)
    return {"id": sid, "document": cset.model_dump(mode="json")}


# --- runs -------------------------------------------------------------------
@router.post("/runs")
def start_run(request: Request, body: RunRequest):
    try:
        run_id = _manager(request).start_run(body.folder_path, body.criteria_set_id)
    except NotADirectoryError:
        raise HTTPException(400, f"not a directory: {body.folder_path}")
    except KeyError as exc:
        raise HTTPException(404, f"criteria set not found: {exc}")
    return {"run_id": run_id}


@router.get("/runs/{run_id}")
def get_run(request: Request, run_id: str):
    prog = run_progress(_db(request), run_id)
    if prog is None:
        raise HTTPException(404, f"run not found: {run_id}")
    return prog


@router.get("/runs/{run_id}/progress")
async def run_progress_sse(request: Request, run_id: str):
    db = _db(request)

    async def gen():
        while True:
            if await request.is_disconnected():
                break
            prog = run_progress(db, run_id)
            if prog is None:
                yield {"event": "error", "data": json.dumps({"message": "run not found"})}
                break
            yield {"event": "progress", "data": json.dumps(prog)}
            if prog["done"]:
                break
            await asyncio.sleep(0.4)

    return EventSourceResponse(gen())


@router.get("/runs/{run_id}/results")
def get_results(request: Request, run_id: str, include_gated: bool = Query(True)):
    data = load_run_results(_db(request), run_id, include_gated=include_gated)
    if data is None:
        raise HTTPException(404, f"run not found: {run_id}")
    return data


@router.post("/runs/{run_id}/rescore")
def rescore(request: Request, run_id: str):
    try:
        _manager(request).rescore(run_id)
    except KeyError:
        raise HTTPException(404, f"run not found: {run_id}")
    return get_results(request, run_id)


@router.get("/runs/{run_id}/export")
def export_run(
    request: Request,
    run_id: str,
    format: str = Query("json", pattern="^(json|csv)$"),
    shortlist_only: bool = Query(False),
):
    db = _db(request)
    if load_run_meta(db, run_id) is None:
        raise HTTPException(404, f"run not found: {run_id}")
    if format == "csv":
        text = export_csv(db, run_id, shortlist_only=shortlist_only)
        return PlainTextResponse(
            text, headers={"Content-Disposition": f'attachment; filename="run-{run_id}.csv"'}
        )
    payload = export_json(db, run_id, shortlist_only=shortlist_only)
    return JSONResponse(
        payload, headers={"Content-Disposition": f'attachment; filename="run-{run_id}.json"'}
    )


# --- AI criteria suggestion -------------------------------------------------
@router.post("/suggest-criteria")
async def suggest_criteria(
    request: Request,
    file: UploadFile = File(...),
    set_id: Optional[str] = Query(None),
    top_k: int = Query(6, ge=1, le=12),
):
    from ..decode.decoder import decode_upload
    from ..suggest.suggester import suggest_from_image

    data = await file.read()
    if not data:
        raise HTTPException(400, "empty upload")
    try:
        img = decode_upload(file.filename or "upload.jpg", data)
    except Exception:
        raise HTTPException(400, "could not decode uploaded image")

    repo = _repo(request)
    cset = None
    if set_id:
        got = repo.get_set(set_id)
        cset = got[1] if got else None
    else:
        _, cset = repo.get_active()
    names = {c.name for c in cset.criteria} if cset else set()
    prompts = {c.prompt_pos for c in cset.criteria if c.prompt_pos} if cset else set()
    return suggest_from_image(img, names, prompts, top_k=top_k)


# --- filesystem browsing / folder picker ------------------------------------
@router.get("/fs/list")
def fs_list(request: Request, path: Optional[str] = Query(None)):
    from ..fs.browser import list_dir
    try:
        return list_dir(path)
    except (NotADirectoryError, FileNotFoundError):
        raise HTTPException(400, f"not a directory: {path}")
    except PermissionError:
        raise HTTPException(403, f"permission denied: {path}")


@router.post("/fs/native-dialog")
def fs_native_dialog(request: Request):
    from ..fs.browser import native_pick
    res = native_pick()
    if not res["available"]:
        raise HTTPException(501, "native folder dialog unavailable on this server")
    return res


# --- scan preview + thumbs --------------------------------------------------
@router.post("/scan/preview")
def scan_preview(request: Request, body: ScanPreviewRequest):
    try:
        refs = scan_folder(body.folder_path)
    except (NotADirectoryError, FileNotFoundError):
        raise HTTPException(400, f"not a directory: {body.folder_path}")
    return {"count": len(refs), "sample": [Path(r.path).name for r in refs[:24]]}


@router.get("/thumbs/{file_hash}")
def get_thumb(request: Request, file_hash: str):
    row = _db(request).conn.execute(
        "SELECT thumb_path FROM images WHERE hash = ?", (file_hash,)
    ).fetchone()
    if row is None or not row["thumb_path"] or not Path(row["thumb_path"]).exists():
        raise HTTPException(404, "thumbnail not found")
    return FileResponse(row["thumb_path"], media_type="image/jpeg")
