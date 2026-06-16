"""FastAPI application: wires the DB + JobManager, mounts the API and the SPA.

Serves the built Vuetify SPA and the REST/SSE API from one origin on 127.0.0.1
(plan §0.4 deployment topology).
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .config import settings
from .api.routes import router as api_router
from .criteria.repository import CriteriaRepository
from .jobs.manager import JobManager
from .persistence.db import connect


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings.ensure_dirs()
    db = connect(settings.db_path)
    app.state.db = db
    app.state.manager = JobManager(db)
    CriteriaRepository(db).seed_if_empty()
    yield
    db.close()


def create_app() -> FastAPI:
    app = FastAPI(title="Photo Culling Tool", version="0.1.0", lifespan=lifespan)

    # Dev convenience: the Vite dev server runs on a different port.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(api_router)

    dist = settings.frontend_dist
    if dist.exists():
        assets = dist / "assets"
        if assets.exists():
            app.mount("/assets", StaticFiles(directory=str(assets)), name="assets")

        index = dist / "index.html"

        @app.get("/{full_path:path}")
        def spa(full_path: str):
            # API paths are handled by the router; everything else serves the SPA.
            candidate = dist / full_path
            if full_path and candidate.is_file():
                return FileResponse(str(candidate))
            if index.exists():
                return FileResponse(str(index))
            return JSONResponse({"detail": "frontend not built"}, status_code=404)
    else:
        @app.get("/")
        def root_placeholder():
            return {
                "app": "Photo Culling Tool",
                "frontend": "not built — run `npm run build` in frontend/, or use the Vite dev server",
                "api_docs": "/docs",
            }

    return app


app = create_app()
