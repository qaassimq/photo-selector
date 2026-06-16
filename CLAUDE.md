# CLAUDE.md

Guidance for Claude Code (and humans) working in this repository.

## What this is

**Photo Culling Tool** — a local, offline assistant that scores and shortlists the
strongest images from a single event shoot (hundreds–thousands of JPEG/RAW frames).
Each image is scored against **user-managed criteria** of two kinds:

- **Technical** — deterministic classical-CV metrics via OpenCV: sharpness
  (variance of Laplacian), exposure/lighting (luma histogram + clipping), contrast
  (RMS / intensity std).
- **Semantic** — open-vocabulary natural-language prompts scored by **OpenCLIP
  ViT-B/32** (`laion2b_s34b_b79k`) via cosine similarity, e.g. "people crying",
  "the bride and groom together". Any free-text prompt works without retraining.

Sub-scores are normalized per shoot, weighted (enabled-only, normalized to sum 1),
gated/penalized by per-criterion thresholds, and combined into a 0–100 `overall`
rank. The full design lives in **[IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md)** —
that document is the source of truth; read it before changing scoring behavior.

## Stack (locked — see plan §0, §8)

| Layer | Choice |
|---|---|
| Backend | Python 3.11+ · FastAPI · Uvicorn |
| CV | OpenCV (`opencv-python-headless`) · NumPy · Pillow |
| RAW | `rawpy` / LibRaw (guarded import — JPEG works without it) |
| Semantic model | PyTorch + `open_clip` ViT-B/32 (`laion2b_s34b_b79k`); ONNX Runtime CPU fallback |
| Persistence | SQLite (system of record) + JSON criteria config |
| Frontend | **Vuetify 3 (Vue 3)** — Material Design 3 — built SPA served by FastAPI on `127.0.0.1` |

## Repo layout

```
photo-selector/
├─ IMPLEMENTATION_PLAN.md   # full design spec (source of truth)
├─ backend/
│  ├─ .venv/                # Python virtual env (not committed)
│  ├─ requirements.txt      # core deps (light)
│  ├─ requirements-ml.txt   # torch + open_clip + onnxruntime (heavy; optional at dev time)
│  ├─ app/
│  │  ├─ api/               # FastAPI routers, Pydantic schemas, static mount
│  │  ├─ ingest/            # scanner.py
│  │  ├─ decode/            # decoder.py, thumbnail.py
│  │  ├─ meta/              # exif.py
│  │  ├─ criteria/          # repository.py, schema.py, io_json.py, defaults.py
│  │  ├─ scoring/           # engine.py, cv_scorers.py, semantic_scorer.py, normalizer.py, ranker.py
│  │  ├─ jobs/              # manager.py, device.py, progress.py
│  │  ├─ persistence/       # db.py, models.py
│  │  └─ export/            # export.py
│  ├─ models/               # cached OpenCLIP / ONNX weights (downloaded on first use)
│  ├─ cache/                # thumbs/, embeddings/
│  └─ tests/                # pytest unit + e2e
├─ frontend/                # Vuetify 3 SPA (Vue 3 + Vite + Pinia)
└─ data/                    # app.sqlite
```

## Dev commands

All Python commands use the venv interpreter. On Windows (this machine):

```bash
# install core deps
backend/.venv/Scripts/python.exe -m pip install -r backend/requirements.txt
# install ML stack (large; CPU build on dev box, CUDA build on the 3070)
backend/.venv/Scripts/python.exe -m pip install -r backend/requirements-ml.txt

# run the API (serves the built SPA + REST on 127.0.0.1:8000)
backend/.venv/Scripts/python.exe -m uvicorn app.main:app --app-dir backend --port 8000

# run tests
backend/.venv/Scripts/python.exe -m pytest backend/tests -q

# frontend (dev)
cd frontend && npm install && npm run dev      # Vite dev server, proxies /api to :8000
cd frontend && npm run build                   # outputs to frontend/dist, served by FastAPI
```

## Hardware adaptation (IMPORTANT)

The plan **targets an RTX 3070 (8 GB VRAM)** as the production machine. **This dev
box is an NVIDIA MX350 (2 GB VRAM) with no CUDA toolkit** — the GPU path will not
fit ViT-L/14 and is too slow to be useful. Therefore:

- The semantic scorer **auto-detects the device**: CUDA only if available *and*
  ≥ 6 GB free, otherwise CPU (ONNX Runtime / torch-CPU). Override with
  `PSEL_DEVICE=cpu|cuda`.
- For dev/test we default to **CPU + ViT-B/32** (small, ~605 MB weights).
- The semantic scorer has a **deterministic fallback embedding backend** used when
  `torch`/`open_clip` are not installed or `PSEL_CLIP_BACKEND=stub` is set. It
  produces reproducible pseudo-embeddings so unit/e2e tests run fast and offline
  without the multi-GB weight download. **It is not a real model** — never ship it
  as the scoring path; it exists only for tests and graceful degradation.

## Rules & conventions

- **The plan is authoritative.** Field names (`direction`, `threshold_mode`,
  `metric_key`, …), the scoring math (p5/p95 normalization for CV, fixed
  `[0.15,0.40]` cosine calibration, `[-0.1,0.2]` neg-pair window), the gate-vs-penalty
  semantics, and the deterministic tie-break chain are all specified in
  IMPLEMENTATION_PLAN.md §5–§6. Do not silently diverge; if you must, update the plan.
- **Criteria are user-managed, never hardcoded.** The seeded "Default" set (plan §5.3)
  is only a first-run seed; everything is editable/removable via the API/UI.
- **Originals are read-only.** The tool never deletes, moves, or rewrites source files.
- **`weight` is stored in `(0, 1]`**; the UI's 0–100 slider divides by 100 at the
  boundary. `threshold` is stored 1:1 in `[0,100]` against the normalized sub-score.
  `threshold = 0` means "thresholding off".
- **Caching:** image embeddings + CV raw metrics are keyed by file hash; editing
  weights/thresholds/direction/enabled is a pure O(n) re-rank with **no** model
  inference (plan §5.4, §6.9). Respect this — don't recompute embeddings on re-rank.
- **Guard heavy/optional imports** (`rawpy`, `torch`, `open_clip`, `onnxruntime`) so
  the app and the test suite import cleanly when they are absent.
- Keep modules in their plan-defined layers; `api` is the only outward-facing edge,
  `persistence`/`decoder` are leaves.
