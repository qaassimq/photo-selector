# Photo Culling Tool — Technical Implementation Plan

> An offline, local-first assistant that scores and shortlists the strongest images from a single event shoot using user-managed technical (classical CV) and semantic (open-vocabulary CLIP) criteria.


**Status:** Plan v1 · **Production target:** RTX 3070 (8 GB VRAM), Windows 11 · **Stack:** FastAPI + PyTorch/OpenCLIP + OpenCV backend, Vuetify 3 (MD3) frontend


## Table of Contents

- [0. Locked Technical Decisions (Source of Truth)](#0-locked-technical-decisions-source-of-truth)
- [1. Overview & Goals](#1-overview-goals)
- [2. Scope & Assumptions](#2-scope-assumptions)
- [3. Architecture](#3-architecture)
- [4. UI/UX Design (Material Design 3)](#4-ui-ux-design-material-design-3)
- [5. Criteria System](#5-criteria-system)
- [6. Scoring Engine](#6-scoring-engine)
- [7. Models & Techniques](#7-models-techniques)
- [8. Tech Stack](#8-tech-stack)
- [9. Module / Component Breakdown](#9-module-component-breakdown)
- [10. Phased Roadmap](#10-phased-roadmap)
- [11. Testing & Validation](#11-testing-validation)
- [12. Risks & Edge Cases](#12-risks-edge-cases)
- [13. AI Criteria Suggestion (from a sample photo)](#13-ai-criteria-suggestion-from-a-sample-photo)

## 0. Locked Technical Decisions (Source of Truth)

_These decisions are referenced by every section below. Build to these unless a later revision supersedes them._

### Photo Culling Tool — Cross-Cutting Decisions Brief (LOCKED)

Single source of truth. All 12 section authors MUST cite these decisions. Target hardware baseline: RTX 3070 (8 GB VRAM), Windows 11, local web-server root with mandatory Python backend.

#### 1. Semantic Model (Open-Vocabulary Image-Text)

| Role | Model | Pretrained tag | Disk | VRAM (fp16, batch 32) | Throughput (3070) |
|---|---|---|---|---|---|
| **Primary (LOCKED)** | OpenCLIP **ViT-B/32** | `laion2b_s34b_b79k` | ~605 MB | ~1.2–1.8 GB (est.) | **~250–400 img/s** (est.) at batch 32, 224px |
| Quality fallback | OpenCLIP ViT-L/14 | `laion2b_s32b_b82k` | ~1.7 GB | ~4–5 GB (est.) | ~40–70 img/s (est.) |
| CPU fallback | ViT-B/32 via **ONNX Runtime** (fp32) | same weights, exported | ~605 MB | n/a (RAM) | ~5–15 img/s (est.), **~20–40× slower** than GPU |

**Decision:** ViT-B/32 is the primary because event culling needs high throughput over thousands of frames, and B/32 fits in 8 GB with large headroom (>5 GB free for RAW decode buffers and OS). ViT-L/14 is offered as an opt-in "high-accuracy" toggle for users with the patience; it still fits 8 GB but throughput drops ~5×. On no-GPU machines we fall back to the ONNX Runtime B/32 path automatically.

**Semantic scoring definition (LOCKED):** Each image is encoded to a normalized embedding `e_img`. Each criterion supplies a **positive** text prompt (and optionally a **negative** prompt), encoded to `e_pos` / `e_neg`. Raw semantic score = `cos(e_img, e_pos)`; with a negative pair it becomes `cos(e_img, e_pos) − cos(e_img, e_neg)`. Cosine sim is the dot product of L2-normalized vectors. Prompts are templated (e.g. "a photo of {x}") and embeddings cached per prompt-set.

#### 2. Classical CV Metrics (deterministic, OpenCV)

All run on a **downscaled preview** (long edge ≈ 1024 px) for speed; deterministic given the same input.

- **Sharpness** = variance of the Laplacian: convert to grayscale, `cv2.Laplacian(gray, cv2.CV_64F).var()`. Higher = sharper. Reported in raw Laplacian-variance units.
- **Exposure/Lighting** = luminance from histogram of luma `Y = 0.299R + 0.587G + 0.114B`: report **mean** and **median** luma (0–255), PLUS `%clipped_high` (pixels ≥ 250) and `%clipped_low` (pixels ≤ 5). Exposure sub-score penalizes deviation of median luma from a mid-target AND high clip percentages.
- **Contrast** = **RMS contrast** = standard deviation of grayscale intensity, `gray.std()`. Higher = more contrast.

#### 3. Normalization & Score Combination (math LOCKED)

**Normalization — robust per-batch percentile with clipping (LOCKED default):** For each enabled criterion, compute the 5th and 95th percentiles (`p5`, `p95`) of the raw metric across the current run's images. Map:

```
sub = clip( (raw − p5) / (p95 − p5), 0, 1 ) * 100
```

This is robust to outliers and self-calibrates to the shoot. **Cosine sims** use fixed calibrated ranges instead (typical CLIP cos range ~0.15–0.40), because per-batch percentiles distort when all images are on-topic: `sub = clip((cos − 0.15)/(0.40 − 0.15),0,1)*100`. Negative-pair scores are min-max clipped to a fixed `[−0.1, 0.2]` window (est.).

**Direction (LOCKED):** Each criterion declares `higher_is_better`. Lower-is-better criteria (e.g. clipping %, blur) invert: `sub = 100 − sub`.

**Weights (LOCKED):** Per-criterion weights are normalized to sum to 1 **across ENABLED criteria only** (disabled criteria are dropped before normalization). Overall:

```
overall = Σ_i ( w_i_normalized * sub_i )   →  0–100
```

**Threshold (LOCKED — BOTH modes per criterion):** Each criterion has a `threshold` and a `threshold_mode ∈ {gate, penalty}`:
- `gate`: if `sub_i < threshold`, the image is excluded from the shortlist (overall still computed for display, flagged "gated").
- `penalty`: `sub_i` is reduced by a soft penalty `sub_i *= 0.5` (est. factor, configurable) rather than excluded.

**Tie-breaking (LOCKED), descending priority:** (1) higher overall score; (2) higher sharpness sub-score; (3) higher semantic sub-score; (4) capture timestamp ascending (EXIF `DateTimeOriginal`); (5) filename lexical ascending. Deterministic.

#### 4. Stack (LOCKED)

**Backend (mandatory):** Python 3.11 · FastAPI · PyTorch + `open_clip` · `opencv-python-headless` · `rawpy`/LibRaw · Pillow · `exifread`+`piexif` · SQLite. **ONNX Runtime** is the CPU fallback inference path.

**Frontend — LOCKED: Vuetify 3 (Vue 3) served as a web app by the local FastAPI backend.**

Rationale and trade-off vs candidates:
- **Vuetify 3** is genuinely MD3, web-native, and slots directly into the "working directory is a local web-server root" constraint — FastAPI serves the built SPA and the JSON API from one origin, zero IPC bridge. Best fit because the backend is already mandatory Python.
- **Flutter desktop** is the most MD3-faithful but forces a Python *sidecar* process + platform-channel plumbing — more moving parts for no decisive UX gain in a data-grid-heavy culling tool. Rejected.
- **Angular Material / React + MUI** are viable web options; rejected to keep a lighter toolchain and because Vuetify's grid/data-table components map cleanly onto thumbnail galleries.
- **Material Web Components** rejected as lower-level (more glue code).

**Deployment topology (LOCKED):** Single local FastAPI process serves both the Vuetify SPA (static build) and the REST API on `127.0.0.1`. Folder access is via **backend filesystem reads** (user pastes/picks a path; backend enumerates). An **optional Tauri wrapper** may be added later purely for native folder-picker dialogs and a desktop window — it is NOT required for v1 and downstream sections must not depend on it.

#### 5. Persistence (LOCKED)

**SQLite as system of record**, with criteria stored as **JSON config** (both in-DB and exportable):

| Table | Key columns |
|---|---|
| `runs` | `id`, `folder_path`, `started_at`, `model_tag`, `device`, `criteria_json` (snapshot) |
| `images` | `id`, `path`, `hash`, `exif_json`, `thumb_path`, `width`, `height` |
| `results` | `run_id`, `image_id`, `criterion_id`, `raw_value`, `sub_score`, `gated` |
| `scores` | `run_id`, `image_id`, `overall`, `shortlisted`, `rank` |
| `criteria_sets` | `id`, `name`, `criteria_json`, `updated_at` |

Criteria live as a **JSON document** (`criteria_json`: list of `{id, type, enabled, weight, direction, threshold, threshold_mode, prompt_pos, prompt_neg}`). The active criteria set persists in `criteria_sets` between runs and each run snapshots the criteria it used (reproducibility). A **JSON file export/import** of any criteria set is provided so users can share/version culling profiles.

#### 6. Pipeline Notes (LOCKED)

1. **Ingest:** backend recursively enumerates the chosen folder; supported = JPEG + common RAW (CR2/CR3, NEF, ARW, RAF, DNG). Each file hashed (path + size + mtime, or content hash optional) for idempotency.
2. **RAW decode:** `rawpy` extracts the **embedded JPEG preview** when present (fast path); else `postprocess(half_size=True)` for a half-resolution decode. Never full-res decode for scoring.
3. **Thumbnails:** generate once, cache to disk (`thumb_path`) keyed by hash; reused across re-runs.
4. **EXIF:** read `DateTimeOriginal`, camera/lens, orientation; stored as `exif_json`.
5. **Batching:** images embedded in GPU batches of **32** (B/32) / **16** (L/14, est.); CV metrics computed CPU-side in parallel with GPU work.
6. **Device selection:** auto — CUDA if available and ≥6 GB free, else ONNX Runtime CPU; user-overridable.
7. **Idempotent re-runs:** unchanged images (same hash) reuse cached embeddings + CV metrics + thumbnails; only weights/thresholds re-applied. Changing criteria re-scores from cache without re-decoding. A new `runs` row is written per scoring run.

## 1. Overview & Goals

### The Problem

A single wedding, concert, or press assignment routinely yields **hundreds to several thousand frames** — bursts of near-identical shots, mistimed blinks, soft focus, blown highlights, and a handful of genuinely decisive moments buried in the noise. Today photographers cull this manually: scrubbing a grid in Lightroom/Photo Mechanic, flagging picks one by one. It is slow (hours per shoot), fatiguing, and **subjective** — the same edit on a different day produces a different shortlist, and "did I miss the best crying-bride frame?" is a real, recurring anxiety. The bottleneck is not artistic judgment; it is the brute-force first pass of rejecting the obviously-unusable and surfacing the obviously-strong.

### Target User

Event, wedding, and press photographers, plus small studios, who shoot **high volume per assignment** and bill on fast turnaround. They work locally on a capable but not exotic machine (baseline **RTX 3070, 8 GB VRAM, Windows 11**), care about privacy (client images never leave the workstation), and want a tool that respects *their* taste rather than imposing a fixed notion of "good."

### What the Tool Does

It is a **local, offline photo-culling assistant**: point it at one shoot's folder of JPEG/RAW, and it produces a **ranked shortlist with transparent per-criterion scores**. Each image is scored against a set of **user-managed criteria** (added/edited/deleted in the UI) of two kinds — *technical* metrics computed with classical CV (sharpness, exposure/lighting, contrast) and *semantic* open-vocabulary prompts scored by OpenCLIP ViT-B/32 (e.g. the seeded "people crying" / "people showing sadness", or any free-text phrase the photographer types). Sub-scores are normalized per shoot, weighted, gated/penalized by thresholds, and combined into a 0–100 overall rank — all served through a Material Design 3 (Vuetify 3) web UI on a local FastAPI backend.

### Success Criteria

| # | Criterion | Target (measurable) |
|---|---|---|
| SC-1 | **Time-to-shortlist** | ≥ 70% reduction in first-pass culling wall-clock vs. fully manual, on a 1,000-image shoot |
| SC-2 | **Keeper recall (top-N)** | ≥ 90% of the photographer's hand-chosen keepers appear in the tool's top-N shortlist (N = 2× the photographer's intended final count) |
| SC-3 | **Throughput** | Sustained **≥ 250 img/s** semantic embedding on the RTX 3070 (ViT-B/32, batch 32, 224 px), per the locked model choice |
| SC-4 | **Reproducibility** | Identical input + identical criteria snapshot → byte-identical ranking (deterministic tie-breaking) |
| SC-5 | **Subjective trust** | ≥ 4/5 median rating from pilot photographers that scores "match how I'd judge these photos" and are explainable per criterion |
| SC-6 | **Fit-on-hardware** | Full pipeline (decode + CV + CLIP) runs within 8 GB VRAM with no OOM on the target GPU |

### Non-goals at a glance

This section does **not** define exclusions; we are not building a RAW editor, DAM/library manager, cloud service, or face-recognition identity database. See the **Scope** section for the full non-goals list and boundary rationale.

## 2. Scope & Assumptions

This section bounds the v1 deliverable. It exists to prevent scope creep into adjacent problem spaces (digital-asset management, retouching, cloud sync) and to make the system's operating preconditions explicit so downstream sections can rely on them.

### 2.1 In Scope

- **Batch folder ingest (JPEG + RAW).** Backend recursively enumerates a user-supplied folder and processes JPEG plus common RAW formats (CR2/CR3, NEF, ARW, RAF, DNG) for a single shoot of hundreds-to-thousands of frames, per the Pipeline (RAW decode prefers the embedded JPEG preview; never full-res decode for scoring).
- **User-managed criteria (technical + semantic).** Add/edit/delete criteria entirely via the MD3 UI — no hardcoded criteria. **Technical** criteria use classical OpenCV metrics (sharpness = variance of Laplacian, exposure/lighting = luma histogram + clipping, contrast = RMS/intensity std). **Semantic** criteria use OpenCLIP ViT-B/32 (`laion2b_s34b_b79k`) open-vocabulary text prompts, seeded with the "people crying" / "people showing sadness" defaults but accepting any free-text positive (and optional negative) prompt.
- **Weighted multi-criterion scoring.** Robust per-batch percentile normalization (calibrated fixed ranges for cosine sims), per-criterion direction inversion, enabled-only weight normalization, and `gate`/`penalty` thresholds, combined into a 0–100 `overall` score with the locked deterministic tie-breaking chain.
- **Ranked shortlist output.** A sortable, filterable ranked list with per-criterion sub-scores and gated/penalized flags surfaced for review.
- **Material Design 3 UI.** Delivered as a Vuetify 3 (Vue 3) SPA served by the local FastAPI backend on `127.0.0.1` from a single origin.
- **Config persistence + export.** Criteria sets persist as JSON in SQLite between runs, each run snapshots the criteria it used, and any criteria set is exportable/importable as a JSON file for sharing and versioning culling profiles.

### 2.2 Out of Scope (v1)

- **No destructive edits or retouching.** No cropping, color/exposure correction, healing, or any pixel modification of originals. Originals are read-only.
- **No cloud upload or remote services.** Fully local; no telemetry, no external API calls, no account.
- **No automatic deletion or file moves.** The tool ranks and flags; it never deletes, moves, or rewrites source files.
- **No face-recognition / identity database by default.** Semantic prompts may reference people generically, but no per-person enrollment, clustering, or identity store ships in v1.
- **No full DAM / library manager.** No multi-shoot catalog, keywording taxonomy, version stacks, or long-lived asset library — scope is one shoot per run.
- **No mobile or touch-first build.** Desktop web (local) only; the optional Tauri wrapper is explicitly not required for v1.

### 2.3 Stated Assumptions

- **Single-shoot batches.** Each run targets one folder representing one event/shoot; per-batch percentile normalization self-calibrates to that set, so mixing unrelated shoots in one folder is unsupported.
- **Local GPU available, with CPU fallback.** Baseline is an RTX 3070 (8 GB VRAM) with CUDA; device auto-selection falls back to the ONNX Runtime CPU path (~20–40× slower) when no suitable GPU is present.
- **Photographer makes the final selection.** The tool assists ranking and triage — it does not decide. Scores, thresholds, and the shortlist are advisory; the human reviews and chooses.
- **Reasonable local file access.** The chosen folder and its files are readable by the backend process, fit on local/attached storage, and are not locked by another application during the run.
- **English-language prompts initially.** Semantic criterion text is authored in English for v1; broader multilingual prompt support is deferred.

## 3. Architecture

The system is a single local FastAPI process that serves the Vuetify 3 SPA and a JSON/REST API on `127.0.0.1`, fronting a scoring engine, a pluggable model runtime, and a SQLite + on-disk cache layer. Scoring runs are long (thousands of frames), so the API never scores synchronously: it enqueues an async job and streams progress back to the browser.

### 3.1 Component boundaries

```
Vuetify 3 SPA  ─HTTP/JSON + WebSocket─►  FastAPI  ─►  Job Manager (async task queue)
                                                          │
                                                          ▼
                                                    Scoring Engine
                                          ┌───────────────┼───────────────┐
                                          ▼               ▼               ▼
                                   Technical CV      Semantic CLIP    Normalize +
                                   scorers           scorer           Weighted Rank
                                   (OpenCV, CPU)     (Model Runtime)
                                          │               │
                                          └──────┬────────┘
                                                 ▼
                                       SQLite (system of record)
                                       + disk cache (thumbs, previews, embeddings)
```

- **Frontend (Vuetify SPA):** owns criteria CRUD, run controls, gallery/data-table, live progress. Stateless beyond UI; all truth comes from the API.
- **FastAPI:** thin transport. Validates requests, persists criteria sets, spawns/cancels jobs, exposes progress (WebSocket primary, polling fallback), serves thumbnails as static files.
- **Job Manager:** an in-process `asyncio` task per run, fed by a bounded work queue. CV work runs in a `ThreadPoolExecutor` (releases the GIL via OpenCV), GPU batches run on the model runtime. Emits progress events.
- **Scoring Engine:** orchestrates ingest → per-image scoring → normalize → rank → shortlist. Stateless across runs; reads/writes cache + SQLite.
- **Model Runtime:** abstracts CUDA (PyTorch + `open_clip`, ViT-B/32) vs ONNX Runtime CPU fallback behind one `encode_images(batch) -> embeddings` / `encode_text(prompts)` interface (device auto-selected per the brief).
- **SQLite + cache:** `runs`/`images`/`results`/`scores`/`criteria_sets` tables; disk holds thumbnails, decoded previews, and CLIP image embeddings keyed by file hash.

### 3.2 End-to-end flow (Mermaid)

```mermaid
flowchart TD
  A[Folder path from user] --> B[Recursive enumerate JPEG/RAW]
  B --> C{Per file: hash = path+size+mtime}
  C -->|cache hit| H[(Embedding + CV + thumb cache)]
  C -->|cache miss| D[Decode: RAW embedded preview / half-size; JPEG load]
  D --> E[Generate preview ~1024px long edge + thumbnail]
  D --> F[Read EXIF: DateTimeOriginal, camera, orientation]
  E --> G1[Technical CV scorers: sharpness / exposure / contrast]
  E --> G2[Semantic CLIP scorer: encode image -> e_img]
  G2 --> H
  G1 --> R[(results: raw_value per criterion)]
  H --> R
  R --> N[Normalize: per-batch p5/p95 OR fixed cosine ranges]
  N --> W[Apply direction, weights sum=1 over enabled, thresholds gate/penalty]
  W --> S[Rank + tie-break -> scores table]
  S --> O[Shortlist UI + JSON/CSV export]
  F --> S
```

### 3.3 End-to-end flow (ASCII fallback)

```
[Folder path]
     |
     v
[Enumerate JPEG/RAW] --> [hash = path+size+mtime] --hit--> [CACHE: embed/CV/thumb]
     |                                |                              |
     | miss                           v                              |
     v                          (skip decode)                        |
[Decode RAW preview / half-size | JPEG] --> [Preview 1024px + Thumb]  |
     |                                              |                 |
     |--> [EXIF: DateTimeOriginal/cam/orient]       |                 |
     |                                              v                 |
     |                       +--> [CV: sharpness/exposure/contrast] --+
     |                       +--> [CLIP encode -> e_img] ------------>+
     |                                                                v
     |                                                  [results: raw_value/criterion]
     v                                                                |
[ ............................. ] -------------------------------------+
                                                                       v
                            [Normalize] -> [direction + weights + thresholds]
                                                                       v
                                              [Rank + tie-break] -> [scores]
                                                                       v
                                              [Shortlist UI / JSON+CSV export]
```

### 3.4 Job / queue model

A run is `POST /runs` → returns `{run_id, job_id}` immediately. The Job Manager runs one `asyncio` task:

1. Enumerate + hash (cheap, fast).
2. Producer dispatches uncached files to a decode/CV `ThreadPoolExecutor`; decoded previews feed a GPU batch buffer of 32 (B/32). CV runs CPU-side in parallel with GPU embedding.
3. After all per-image raw values land, normalize → weight → rank in one pass.

Progress is pushed over `WS /runs/{run_id}/events` as `{stage, processed, total, eta}`; clients lacking WS poll `GET /runs/{run_id}/status`. Jobs are cancellable (`DELETE /runs/{run_id}`); a cooperative flag is checked between batches. Only one heavy run executes at a time (GPU memory is the constraint); additional requests queue.

### 3.5 Caching boundaries

| Artifact | Key | Lifetime | Reused for |
|---|---|---|---|
| Thumbnail | file hash | persistent (`images.thumb_path`) | gallery, all re-runs |
| Decoded preview | file hash | persistent on disk | CV + CLIP encode |
| CLIP image embedding | file hash + `model_tag` | persistent | re-scoring after criteria edits |
| Text-prompt embedding | prompt string + template | per prompt-set | shared across all images |

Embeddings are keyed by **file hash + model tag** so they survive across runs and only invalidate when pixels or the model change.

### 3.6 Edit a criterion and re-rank without re-embedding

Image embeddings and CV raw metrics depend only on pixels, never on criteria config. Editing a weight, threshold, direction, or even a CLIP prompt triggers a lightweight re-score that **never touches the decode/embed path**:

- **Technical change** (weight/threshold/direction/enable): re-read cached `raw_value`s from `results`, re-run §3 normalize → weight → rank. No decode, no GPU.
- **Prompt change** (semantic): encode only the new positive/negative **text** prompt(s) — one tiny `encode_text` call — then recompute `cos(e_img, e_pos)` against the **already-cached** `e_img` vectors (a vectorized dot product over all images). Still no image re-encode.

Each such re-score writes a fresh `runs` row (snapshotting `criteria_json`) and new `scores`/`results` rows, keeping reproducibility while making criteria iteration effectively instant on thousands of images.

## 4. UI/UX Design (Material Design 3)

The frontend is **Vuetify 3 (Vue 3)** served as a static SPA by the local FastAPI process on `127.0.0.1` (per the stack decision). Vuetify ships MD3 components, the MD3 type scale, and a token-driven theming system out of the box, so this section maps culling workflows onto Vuetify primitives and pins down the design tokens. All data flows through the same-origin REST API; no IPC bridge exists in v1.

### 4.1 Component Set

| MD3 component | Vuetify component | Where it's used |
|---|---|---|
| Top app bar | `v-app-bar` | Persistent header: app title, active criteria-set name, model/device indicator, global actions (theme toggle, settings menu). |
| Navigation rail | `v-navigation-rail` (compact) | Left rail with the four primary destinations: Import, Criteria, Processing, Results. Icons + labels; collapses to icon-only below 1280px. |
| Navigation drawer | `v-navigation-drawer` | Results screen secondary drawer: filters & sort controls (slide-in on narrow widths). |
| Cards | `v-card` | Batch summary card (Import), each criterion row container (Criteria), each thumbnail tile (Results). Elevation level 1 default, level 3 on hover/selection. |
| Lists | `v-list` / `v-list-item` | Criteria list, per-criterion breakdown rows, recent-folders list. |
| Sliders | `v-slider` | Per-criterion **weight** (0–100, shown as normalized %) and **threshold** (0–100). Discrete ticks at 10. |
| Switches | `v-switch` | Per-criterion **enabled** toggle; reduced-motion and dark-mode toggles in settings. |
| Segmented buttons | `v-btn-toggle` (mandatory single-select) | Criterion **direction** (`higher_is_better` / `lower_is_better`), **threshold_mode** (`gate` / `penalty`), Results layout (Grid / List). |
| Dialogs | `v-dialog` | Add / Edit / Delete criterion; Export options; Cancel-run confirm. |
| Chips | `v-chip` / `v-chip-group` | Criterion **type tags** (`Technical` / `Semantic`), active **filter chips** (e.g. "passed threshold", "score ≥ 70", "criterion: sharpness"), selection-count chip. |
| Snackbars | `v-snackbar` | Transient feedback: "Criteria set saved", "Export written to …", "Run cancelled", errors. |
| Progress indicators | `v-progress-linear` (determinate), `v-progress-circular` (indeterminate spin-up) | Per-stage processing bars; thumbnail-load shimmer. |
| Menus | `v-menu` | Top-bar settings/overflow, sort menu, per-image context menu (open in OS, copy path). |
| Badges | `v-badge` | Count of gated images, count of selected images on the Export button, "Cached" marker on re-runs. |

### 4.2 Theming Tokens

Vuetify's theme is configured from a **single seed color**, with role tokens derived per MD3 tonal-palette guidance.

- **Seed:** `#3D5BFF` (a confident indigo-blue — neutral, "tool-like", not brand-loud).
- **Color roles** (light / dark surfaces both generated; dark is the default for photo review to reduce glare and keep image colors honest):

| Role | Light | Dark | Use |
|---|---|---|---|
| `primary` | `#3D5BFF` | `#B7C3FF` | Primary actions, slider tracks, selected nav. |
| `secondary` | `#5A5D72` | `#C3C5DD` | Switches, secondary chips, supporting controls. |
| `tertiary` | `#7A5368` | `#EBB8D3` | Accent for semantic-criterion highlights / CLIP badges. |
| `surface` | `#FBF8FF` | `#121318` | Page background. |
| `surface-container` | `#EFEDF4` | `#1E1F25` | Cards, dialogs, rails. |
| `error` | `#BA1A1A` | `#FFB4AB` | Validation, gated-out state. |
| `on-surface` | `#1B1B21` | `#E4E1E9` | Body text (verified ≥ 4.5:1 on its surface). |

- **Type scale (MD3 roles → CSS):** `display-large` 57/64, `headline-medium` 28/36 (screen titles), `title-large` 22/28 (card headers / criterion names), `title-medium` 16/24 (dialog field groups), `body-large` 16/24 (descriptions), `body-medium` 14/20 (table cells, breakdown rows), `label-large` 14/20 (buttons, chips), `label-small` 11/16 (badges, captions, axis ticks). Roboto / Roboto Flex.
- **Elevation:** Level 0 (rail surface), Level 1 (resting cards), Level 2 (app bar on scroll), Level 3 (dialogs, hovered/selected tile), Level 4 (menus). Use MD3 tonal elevation (surface-tint overlay) rather than hard shadows in dark mode.
- **Shape / corner tokens:** `none` 0, `extra-small` 4dp (chips, text fields), `small` 8dp (buttons), `medium` 12dp (cards, thumbnails), `large` 16dp (dialogs, bottom sheets), `full` (FAB, switch thumbs). Thumbnails use `medium` so the image dominates.
- **Spacing:** strict **8dp grid** (`v-card` padding 16, list-item gutter 16, inter-card gap 8, dense table row 8). 4dp permitted only inside compact controls (chip internal padding).

### 4.3 Key Screens

#### (a) Photo Import / Batch Selection

```
┌─ Photo Culler ───────────────── [model: ViT-B/32 · CUDA] [⋮] ─┐
│ ▌Import   Criteria   Processing   Results        (nav rail) │
├──────────────────────────────────────────────────────────────┤
│  Select shoot folder                            [headline]   │
│  ┌────────────────────────────────────────────┐  ┌────────┐ │
│  │ C:\shoots\2026-06-14_wedding\               │  │ Browse │ │
│  └────────────────────────────────────────────┘  └────────┘ │
│  Recent:  ⟨2026-06-07_gala⟩  ⟨studio_test⟩      (chips)      │
│  ┌─ Batch summary (card) ─────────────────────────────────┐ │
│  │  1,284 files   ·  912 JPEG  ·  372 RAW (CR3/NEF/ARW)   │ │
│  │  ⚠ 6 unreadable    ✓ 318 already cached (badge)        │ │
│  └────────────────────────────────────────────────────────┘ │
│                                       [ Scan ]  [ Start ▶ ] │
└──────────────────────────────────────────────────────────────┘
```
Interaction: user pastes or picks a path (`Browse` calls the backend enumerate endpoint — no native dialog in v1). "Scan" triggers recursive enumeration + hashing and populates the summary card live. The "already cached" badge previews idempotent reuse. `Start` is disabled until a valid folder with ≥1 supported file resolves; an active criteria set must exist (otherwise an inline alert links to Criteria).

#### (b) Criteria Management

```
┌─ Criteria  ·  set: "Emotive event" ▾ ───── [Import JSON][Export JSON][+ Add] ┐
├──────────────────────────────────────────────────────────────────────────────┤
│ ⣿  Sharpness            [Technical]   higher▸  weight ▭▭▭▭▭▭──── 24%  ●enabled │
│      gate · thr 30                                            [Edit] [Delete] │
│ ⣿  Exposure             [Technical]   higher▸  weight ▭▭▭────── 14%  ●enabled │
│ ⣿  Contrast             [Technical]   higher▸  weight ▭▭──────── 9%  ○off     │
│ ⣿  "people crying"      [Semantic]    higher▸  weight ▭▭▭▭▭▭▭▭ 31%  ●enabled │
│      −neg: "neutral face"  · penalty · thr 45                                  │
│ ⣿  "people showing sadness" [Semantic] higher▸ weight ▭▭▭▭▭── 22%  ●enabled  │
├──────────────────────────────────────────────────────────────────────────────┤
│ Normalized weights (enabled only) sum to 100%.                  [Save set]    │
└──────────────────────────────────────────────────────────────────────────────┘
```
Each row is a `v-list-item` inside a `v-card`: drag handle (reorder), name, type chip, direction segmented indicator, inline weight `v-slider`, normalized-% readout (recomputed across enabled rows on every change, per the locked weight math), and an enable `v-switch`. Disabling a row instantly redistributes the displayed percentages.

**Add / Edit dialog** (`v-dialog`, large corners, level 3):

```
┌─ Edit criterion ───────────────────────────────┐
│ Name        [ people crying              ]      │  title-medium
│ Type        (•Technical) (•Semantic)  ‹segmented›│
│ ── Semantic only ──────────────────────────────│
│ Positive prompt  [ people crying              ] │
│ Negative prompt  [ neutral calm face   ](opt.)  │
│ ── Common ─────────────────────────────────────│
│ Direction   (higher is better)(lower is better) │
│ Weight      ───────●──────────  62  /100        │
│ Threshold   ──────────●───────  45  /100        │
│ Mode        ( gate )( penalty )                 │
│ Enabled     [●]                                 │
│                         [ Cancel ]  [ Save ]    │
└─────────────────────────────────────────────────┘
```
Semantic fields appear only when Type = Semantic (the technical metric is auto-bound to sharpness/exposure/contrast via a sub-select when Type = Technical). Validation: name required + unique, prompt required for semantic, weight > 0 to enable. `Delete` opens a small confirm `v-dialog`; deletion is undoable via snackbar action for 6 s.

#### (c) Processing / Progress

```
┌─ Processing 1,284 images ─────────────────────────────────┐
│  Decode + thumbnails  ▰▰▰▰▰▰▰▰▰▰  100%   1284/1284         │
│  CLIP embeddings      ▰▰▰▰▰▰▱▱▱▱   58%    744/1284  (b=32) │
│  CV metrics           ▰▰▰▰▰▰▰▱▱▱   71%    912/1284         │
│  Scoring + ranking    ▱▱▱▱▱▱▱▱▱▱    0%                     │
│                                                            │
│  Elapsed 0:42  ·  ETA ~0:31  ·  ~410 img/s  ·  3.1 GB VRAM │
│                                            [ Cancel run ]  │
└────────────────────────────────────────────────────────────┘
```
Four determinate `v-progress-linear` bars (one per pipeline stage). ETA = remaining ÷ trailing-window throughput; updated via server-sent events / WebSocket from the backend. `Cancel` confirms, then halts the worker; already-computed embeddings/metrics persist to cache so a resumed run is incremental. A spin-up `v-progress-circular` shows during model load before the first batch reports.

#### (d) Results

```
┌─ Results · 1,284 scored · 318 shortlisted ─ sort:[overall▾] [Grid|List] [⤓ Export(42)]┐
│ Filters: ⟨score ≥ 70⟩ ⟨passed threshold⟩ ⟨criterion: people crying⟩  [+]   (chips) │
├─────────────────────────────────────────────────────────────────────────────────────┤
│ ┌─#1──────┐ ┌─#2──────┐ ┌─#3──────┐ ┌─#4 ⚠gated┐                                     │
│ │ [thumb] │ │ [thumb] │ │ [thumb] │ │ [thumb]  │   ☐ multi-select via top-left check  │
│ │ 91 ▰▰▰▰▰│ │ 88 ▰▰▰▰▱│ │ 84 ▰▰▰▰▱│ │ 79 ▰▰▰▱▱ │   overall score + bar + numeral      │
│ │ ★★★★★    │ │ ★★★★☆    │ │ ★★★★☆    │ │ ✕ gated  │   (star = colorblind-safe glyph)   │
│ │ ▾break  │ │ ▾break  │ │ ▾break  │ │ ▾break   │                                       │
│ └─────────┘ └─────────┘ └─────────┘ └──────────┘                                     │
│  ▾ expanded breakdown (#1):                                                           │
│    Sharpness  86 ▰▰▰▰▱  pass    Exposure 78 ▰▰▰▰▱  pass                              │
│    people crying 94 ▰▰▰▰▰ pass  sadness  90 ▰▰▰▰▰ pass   raw cos 0.34 →94            │
└───────────────────────────────────────────────────────────────────────────────────────┘
```
Each tile is a `v-card` with the thumbnail, overall 0–100 numeral + `v-progress-linear` bar + a star glyph, a gated `v-chip` when excluded, and a `▾` expander revealing per-criterion `sub_score` rows (raw value, normalized score, threshold pass/fail) — values come straight from the `results` table. **Sort** menu offers overall, any single criterion, capture time, filename (tie-break order matches the locked rule). **Filter** chips compose AND-style: score ranges, threshold pass/fail, gated/penalized, and per-criterion thresholds. Multi-select (checkbox per tile, shift-range, Ctrl/Cmd-click) feeds the **Export** `v-dialog`: CSV (full score matrix), JSON (results + criteria snapshot), copy-to-folder (writes selected files to a chosen subfolder), and XMP sidecar rating (overall mapped to 1–5 stars). Export progress shows in a snackbar with the output path.

### 4.4 Accessibility

- **Contrast:** all body/label text meets WCAG AA ≥ 4.5:1; large titles and disabled states ≥ 3:1. Score bars pair color with a numeral and a 5-star glyph so judgement is never **color-only** (colorblind-safe); gated/penalized states add a `✕`/`~` glyph and text label, not just a red tint.
- **Keyboard & focus:** logical focus order top-bar → rail → main content → contextual drawer; every interactive element is tab-reachable. Results grid supports arrow-key navigation between tiles, `Space` to select, `Enter` to expand, `E` to export selection. Dialogs trap focus and restore it on close; `Esc` cancels.
- **Hit targets:** all controls ≥ **48×48dp** (Vuetify density `default`); the thumbnail checkbox and expander use 48dp touch zones even though the icon is smaller.
- **Screen-reader labels:** `aria-label` on icon-only buttons (rail items, sort, export), sliders announce role + value + unit ("Sharpness weight, 24 percent"), each tile exposes an `aria-label` summarizing rank, overall score, and pass/fail. Progress bars expose `aria-valuenow`/`valuetext`.
- **Reduced motion:** honor `prefers-reduced-motion` — disable card hover lifts, snackbar slide, and thumbnail shimmer; replace with instant state changes. Exposed as an explicit override switch in settings.

## 5. Criteria System

Criteria are first-class, user-managed objects. They are stored as a JSON document (`criteria_json`) inside `criteria_sets` and snapshotted into each `runs` row for reproducibility (see Persistence brief §5). This section defines the canonical criterion data model, the seeded defaults, the add/edit/delete flows with their cache-invalidation rules, and the persistence/migration story.

### 5.1 Criterion Data Model

Every criterion — technical or semantic — shares one schema. Type-specific fields are nullable and only meaningful for that type. **Field names below are authoritative and are reused verbatim by the Scoring and UI sections; where another section needs the boolean "higher is better" sense, it derives it from `direction` (`higher_is_better := direction == "higher"`) rather than introducing a separate stored field.**

| Field | Type | Applies to | Notes |
|---|---|---|---|
| `id` | string (uuid) | both | Stable key; referenced by `results.criterion_id`. |
| `name` | string | both | Unique within a set (case-insensitive). Shown as the column header in the gallery/table. |
| `type` | enum `technical` \| `semantic` | both | Drives which fields are required. |
| `enabled` | bool | both | Disabled criteria are dropped before weight normalization. |
| `weight` | float `(0, 1]` (pre-normalized) | both | Relative weight; normalized across enabled criteria at score time. **Stored in the `(0, 1]` range; the UI's 0–100 weight slider maps to this by `weight = slider / 100` (see §5.3 and the UI section).** |
| `direction` | enum `higher` \| `lower` | both | **Canonical field carrying the "higher is better" semantics.** Scoring derives `higher_is_better := (direction == "higher")`; `direction == "lower"` inverts the normalized sub-score: `sub = 100 − sub` (brief §3 "Direction"). |
| `threshold` | float `[0, 100]` | both | Compared against the **normalized** sub-score (0–100). See §5.2 for the meaning of `threshold = 0`. |
| `threshold_mode` | enum `gate` \| `penalty` | both | `gate` excludes from shortlist; `penalty` applies `sub *= 0.5` (brief §3). |
| `metric_key` | enum `sharpness` \| `exposure` \| `contrast` | technical | Selects the OpenCV metric (brief §2). |
| `params` | object | technical | Per-metric tunables (see below); omitted ⇒ defaults. |
| `prompt_pos` | string (non-empty) | semantic | Positive text prompt for OpenCLIP. |
| `prompt_neg` | string \| null | semantic | Optional negative prompt; enables the `cos(pos) − cos(neg)` form. |
| `created_at` | ISO-8601 string | both | Set on add. |
| `updated_at` | ISO-8601 string | both | Bumped on any edit. |

> **Note on `direction` vs `higher_is_better`:** the brief's `criteria_json` field list (§5) names this field `direction`, and that is the only stored representation. `higher_is_better` is **not a persisted field** — it is an internal boolean the Scoring section computes on the fly from `direction`. There is exactly one source of truth.

Recognized `params` per `metric_key` (all optional, defaults baked in):

- `sharpness`: none required.
- `exposure`: `mid_target` (median-luma target, default `128`), `clip_high` (`250`), `clip_low` (`5`).
- `contrast`: none required.

### 5.2 Threshold Semantics (and the `threshold = 0` convention)

`threshold` is compared against the **normalized** sub-score, which is always in `[0, 100]`. The gate/penalty rule (brief §3) fires when `sub_i < threshold`. Therefore:

- **`threshold = 0` means "no thresholding applied," by design.** Because `sub_i ≥ 0` always holds, `sub_i < 0` can never be true, so neither a gate nor a penalty can ever trigger. We treat `0` as the explicit "off" sentinel for the threshold mechanism — the `threshold_mode` value is then irrelevant (kept only so a later non-zero edit has a mode to fall back on).
- **A meaningful threshold is any value `> 0`.** For `gate`, images scoring below it are excluded from the shortlist (overall still shown, flagged "gated"). For `penalty`, their sub-score is halved.

Seed criteria that are meant to actually filter/penalize therefore ship with **non-zero** thresholds (see §5.3). This keeps the "tears of joy" mitigation in Risks §12 effective: the seeded crying/sadness criteria carry a non-zero penalty threshold so low-confidence semantic matches are softly demoted and surfaced as such, rather than the threshold being inert dead code.

### 5.3 Seeded Criteria Set (concrete JSON)

On first run the app seeds one active set, `"Default"`, with two semantic and three technical criteria. This is the exact `criteria_json` shape used in-DB and for file export. Note the **non-zero** thresholds on the semantic seeds (matching the 30–45 range shown in the UI section's mockup) so the seeded penalty actually applies:

```json
{
  "schema_version": 1,
  "name": "Default",
  "criteria": [
    { "id": "c-cry", "name": "People crying", "type": "semantic",
      "enabled": true, "weight": 0.30, "direction": "higher",
      "threshold": 40, "threshold_mode": "penalty",
      "prompt_pos": "people crying", "prompt_neg": "a calm neutral scene",
      "created_at": "2026-06-16T00:00:00Z", "updated_at": "2026-06-16T00:00:00Z" },

    { "id": "c-sad", "name": "Showing sadness", "type": "semantic",
      "enabled": true, "weight": 0.20, "direction": "higher",
      "threshold": 35, "threshold_mode": "penalty",
      "prompt_pos": "people showing sadness", "prompt_neg": "people smiling and happy",
      "created_at": "2026-06-16T00:00:00Z", "updated_at": "2026-06-16T00:00:00Z" },

    { "id": "c-sharp", "name": "Sharpness", "type": "technical",
      "metric_key": "sharpness", "params": {},
      "enabled": true, "weight": 0.25, "direction": "higher",
      "threshold": 35, "threshold_mode": "gate",
      "created_at": "2026-06-16T00:00:00Z", "updated_at": "2026-06-16T00:00:00Z" },

    { "id": "c-exp", "name": "Exposure", "type": "technical",
      "metric_key": "exposure", "params": { "mid_target": 128, "clip_high": 250, "clip_low": 5 },
      "enabled": true, "weight": 0.15, "direction": "higher",
      "threshold": 20, "threshold_mode": "penalty",
      "created_at": "2026-06-16T00:00:00Z", "updated_at": "2026-06-16T00:00:00Z" },

    { "id": "c-con", "name": "Contrast", "type": "technical",
      "metric_key": "contrast", "params": {},
      "enabled": true, "weight": 0.10, "direction": "higher",
      "threshold": 0, "threshold_mode": "penalty",
      "created_at": "2026-06-16T00:00:00Z", "updated_at": "2026-06-16T00:00:00Z" }
  ]
}
```

- Pre-normalized weights need not sum to 1; the scorer normalizes across enabled criteria. (Here they happen to sum to 1.00.)
- `c-cry` / `c-sad` use **`threshold > 0` + `penalty`**: semantic matches below ~35–40/100 are softly demoted (×0.5) instead of hard-excluded, since open-vocabulary CLIP confidence is noisy — this is the §12 "tears of joy" safety valve.
- `c-sharp` uses **`gate`** at 35: visibly soft frames drop out of the shortlist entirely.
- `c-con` keeps `threshold = 0` deliberately — contrast contributes to the weighted score but never gates or penalizes (per §5.2, `0` = thresholding off).

### 5.4 Add / Edit / Delete Flows

All mutations go through `PUT /criteria-sets/{id}` (full document) validated server-side before persisting. The UI edits a working copy and sends the whole document; the backend is the validation authority.

**Units at the boundary (UI ↔ stored):** the UI presents `weight` and `threshold` on **0–100 sliders** for ergonomics. `threshold` is stored 1:1 (it is already a 0–100 normalized-score threshold). `weight` is stored in `(0, 1]`, so the client **divides the slider value by 100** before sending (`weight = slider / 100`); on load it multiplies back (`slider = round(weight * 100)`). A slider at `0` is not a valid weight — the UI clamps the minimum to `1` (⇒ stored `0.01`) so the stored constraint `(0, 1]` always holds. This conversion is the single agreed contract between this section and the UI section; the backend does **not** accept 0–100 weights.

**Validation (reject with 422 + field path on failure):**
- `name` non-empty and unique within the set (case-insensitive).
- `weight` in `(0, 1]` (i.e. `0 < weight ≤ 1` — already converted from the slider); `threshold` in `[0, 100]`.
- `type=semantic` ⇒ `prompt_pos` non-empty (trimmed); `prompt_neg` null or non-empty.
- `type=technical` ⇒ `metric_key` valid; unknown `params` keys rejected.
- Enums (`direction`, `threshold_mode`, `type`) constrained.

**Cache-invalidation rules** (the core of incremental re-scoring; see Pipeline brief §6.7):

| Edit | Effect | Recompute cost |
|---|---|---|
| `weight`, `threshold`, `threshold_mode`, `direction`, `enabled` | Instant re-rank only | None — re-apply combine math over cached `sub_score`s. |
| Semantic `prompt_pos`/`prompt_neg` change | Invalidate that criterion's `sub_score`s + cached prompt embedding; **image embeddings (`e_img`) are NOT invalidated** | Re-encode prompt(s) only, re-cosine against cached image embeddings. |
| Technical `metric_key`/`params` change | Invalidate that criterion's `raw_value`+`sub_score`s | Re-run that CV metric on cached previews; no re-decode. |
| **Add** criterion | New `results` rows computed; others untouched | Per-criterion compute over cached previews/embeddings. |
| **Delete** criterion | Soft-handled: existing `runs` snapshots retain it (reproducibility); dropped from active set going forward | None. |

Note that a `direction` flip is pure re-rank: inversion (`sub = 100 − sub`) is applied at combine time, so cached raw `sub_score`s remain valid. Edits never invalidate `images`, thumbnails, or `e_img`. Changing only weights/thresholds/direction/enabled is a pure re-rank (`POST /runs/{id}/rescore`) that returns updated `scores` without touching `results`.

### 5.5 Config Persistence, Versioning & Seeding

- **System of record:** the active set lives in `criteria_sets` (one row flagged active). Each scoring run copies the full document into `runs.criteria_json` so a run is reproducible even after the set is later edited.
- **Export/import:** `GET /criteria-sets/{id}/export` returns the §5.3 JSON verbatim; `POST /criteria-sets/import` validates and inserts it (new `id`, regenerated criterion ids on collision). This lets photographers share/version culling profiles as plain files. Imports run through the same §5.4 validation, including the `(0, 1]` weight check — externally authored files must already use stored-range weights.
- **Schema versioning:** every document carries `schema_version` (currently `1`). On load, a migration ladder upgrades older docs (e.g. `v0 → v1` adds `threshold_mode`, defaulting to `penalty`) before validation. Imports of a newer version than the app supports are rejected with a clear message.
- **First-run seeding:** if `criteria_sets` is empty at startup, the backend inserts the §5.3 `"Default"` set and marks it active. Seeding is idempotent — keyed on table emptiness, never overwriting a user-modified set.

## 6. Scoring Engine

The scoring engine consumes cached per-image artifacts (CLIP embedding + classical CV raw metrics) and the active criteria JSON, then produces a normalized, weighted, ranked shortlist. It is split into a **router** (dispatch per criterion), a **normalizer** (raw → 0–100), a **combiner** (weights + thresholds), and a **ranker**. Critically, only the per-image *encoding* touches the model; everything below is pure CPU arithmetic, so re-ranking after a weight/threshold edit is **O(n) with zero model inference**.

### 6.1 Loading enabled criteria

Criteria load from the active `criteria_sets.criteria_json` (or a run snapshot). Each entry: `{id, type, enabled, weight, direction, threshold, threshold_mode, prompt_pos, prompt_neg}`. Technical entries additionally carry a `metric_key` (`sharpness`, `exposure`, `contrast`) that selects the CV scorer. The engine filters to `enabled == true` once, up front — disabled criteria never reach the router and are excluded before weight normalization (§6.4).

### 6.2 Router: dispatching each criterion to its scorer

```
def route(criterion, image_artifacts, run_ctx):
    if criterion.type == "technical":
        return TECH_SCORERS[criterion.metric_key](image_artifacts.cv)   # raw float
    elif criterion.type == "semantic":
        return semantic_raw(image_artifacts.embedding, criterion, run_ctx.prompt_cache)
```

`TECH_SCORERS` maps a `metric_key` to a pure function reading the precomputed CV dict (`sharpness`, `mean_luma`, `median_luma`, `pct_clip_high`, `pct_clip_low`, `contrast`). The semantic path reads the cached image embedding and a cached prompt embedding — never re-decoding pixels.

### 6.3 Per-criterion raw scores

**Technical (per the brief's formulas, computed on the ≈1024 px preview):**
- `sharpness` = `cv2.Laplacian(gray, CV_64F).var()` (raw Laplacian-variance units, higher = sharper).
- `exposure` = derived from luma `Y = 0.299R + 0.587G + 0.114B`. Raw value = a deviation penalty combining `|median_luma − mid_target|` and clip percentages; declared `higher_is_better=false` so it inverts (§6.4). `mean_luma`, `median_luma`, `pct_clip_high (≥250)`, `pct_clip_low (≤5)` are all stored for breakdown display.
- `contrast` = `gray.std()` (RMS contrast, higher = more).

**Semantic (cosine of L2-normalized vectors):** with `e_img` (cached, normalized) and prompt embeddings `e_pos` / optional `e_neg`:

```
raw = dot(e_img, e_pos)                       # positive only
raw = dot(e_img, e_pos) - dot(e_img, e_neg)   # positive + negative margin
```

The negative prompt is a **contrasting** description (e.g. crying's seeded default `prompt_neg = "a calm neutral scene"`, see §5.2; the Risks section §12 hardens it to `"people crying tears of joy, happy, laughing"` to separate sadness from joyful tears). It must never be another criterion's positive prompt. Prompts are templated ("a photo of {x}") and embeddings cached per prompt text, so two criteria sharing a prompt encode it once.

### 6.4 Normalization to 0–100 and direction

Per the brief, **technical** metrics use robust per-batch percentile clipping across the run's images; **cosine** scores use fixed calibrated ranges (per-batch would distort when all frames are on-topic).

```
# technical
p5, p95 = percentile(raws, 5), percentile(raws, 95)
sub = clip((raw - p5) / (p95 - p5 + EPS), 0, 1) * 100

# semantic, positive-only cosine
sub = clip((cos - 0.15) / (0.40 - 0.15), 0, 1) * 100
# semantic, pos-minus-neg margin
sub = clip((margin - (-0.1)) / (0.2 - (-0.1)), 0, 1) * 100

# direction inversion (lower-is-better: blur, clipping, exposure-deviation)
if not criterion.higher_is_better:
    sub = 100 - sub
```

### 6.5 Weighted combination, gate and penalty

Weights are normalized **across enabled criteria only**, so they sum to 1 after disabled criteria are dropped. Each criterion's `threshold_mode` is applied to its `sub_i` before the weighted sum: `gate` flags the image out of the shortlist (overall is still computed for display from the **unmodified** sub); `penalty` multiplies `sub_i` by the configurable factor (default 0.5) and the reduced value flows into the weighted sum.

```
def combine(per_crit, criteria):
    wsum = sum(c.weight for c in criteria)           # enabled only
    overall, gated = 0.0, False
    for c in criteria:
        sub = per_crit[c.id].sub
        if sub < c.threshold:
            if c.threshold_mode == "gate":      gated = True          # sub unchanged
            elif c.threshold_mode == "penalty": sub *= PENALTY_FACTOR  # 0.5
        per_crit[c.id].effective_sub = sub
        overall += (c.weight / wsum) * sub
    return overall, gated   # overall in 0–100
```

Note the asymmetry that matches the brief: a `gate` trip sets the exclusion flag but leaves `effective_sub == sub` (so the displayed overall still reflects the raw sub), whereas a `penalty` trip both records the reduced `effective_sub` and feeds it into `overall`.

### 6.6 Full per-batch pipeline

```
def score_run(images, criteria, run_ctx):
    crits = [c for c in criteria if c.enabled]
    prompt_cache = encode_prompts(crits, run_ctx.model)   # text encode, cached

    # 1. gather raws (model inference only on cache-miss embeddings)
    raws = defaultdict(list)
    for img in images:
        art = artifact_cache.get_or_compute(img)          # embedding + cv (cached by hash)
        for c in crits:
            img.raw[c.id] = route(c, art, run_ctx)
            raws[c.id].append(img.raw[c.id])

    # 2. fit per-batch percentiles for technical metrics
    norm_ctx = {c.id: percentiles(raws[c.id]) for c in crits if c.type == "technical"}

    # 3. normalize -> combine -> assemble breakdown
    for img in images:
        per_crit = {}
        for c in crits:
            sub = normalize(img.raw[c.id], c, norm_ctx)
            per_crit[c.id] = ScoreCell(c.id, img.raw[c.id], sub)
        img.overall, img.gated = combine(per_crit, crits)
        img.breakdown = per_crit
    rank(images, crits)
    return images
```

### 6.7 Ranking and tie-breaks

The shortlist excludes `gated` images. Remaining images sort by the brief's deterministic descending priority: (1) higher overall; (2) higher sharpness sub-score; (3) higher semantic sub-score; (4) capture timestamp ascending; (5) filename lexical ascending.

Because criteria are **user-managed** — sharpness may be renamed/deleted, and there may be zero, one, or many semantic criteria — the two middle keys are resolved by *role*, not by a fixed criterion id, and degrade deterministically when the role is absent:

| Tie-break key | Resolution over the enabled criteria (`crits`) | If absent |
|---|---|---|
| `tb_sharpness` | the **technical** criterion with `metric_key == "sharpness"`; use its `effective_sub` | `0.0` |
| `tb_semantic` | **mean** of `effective_sub` over all enabled **semantic** criteria (mean keeps it stable as criteria are added/removed and avoids one prompt dominating the tie-break) | `0.0` |

```
def rank(images, crits):
    sharp_id = next((c.id for c in crits
                     if c.type == "technical" and c.metric_key == "sharpness"), None)
    sem_ids  = [c.id for c in crits if c.type == "semantic"]

    def tb_sharpness(img):
        return img.breakdown[sharp_id].effective_sub if sharp_id else 0.0
    def tb_semantic(img):
        if not sem_ids: return 0.0
        return sum(img.breakdown[i].effective_sub for i in sem_ids) / len(sem_ids)

    shortlist = sorted(
        (img for img in images if not img.gated),
        key=lambda img: (-img.overall, -tb_sharpness(img), -tb_semantic(img),
                         img.exif_DateTimeOriginal or MAX_DT,   # missing EXIF sorts last
                         img.filename),
    )
    for rank_i, img in enumerate(shortlist, start=1):
        img.rank, img.shortlisted = rank_i, True   # written to `scores`
```

All keys are total and deterministic: the `0.0` fallbacks, the `MAX_DT` sentinel for missing `DateTimeOriginal`, and the final filename key guarantee a stable order even when sharpness/semantic roles are absent or timestamps are missing.

### 6.8 Per-image score breakdown object

Returned per image and persisted to `results` (one row per `criterion_id`) + `scores`. The example below is internally self-consistent: weights `0.5 / 0.5` are already normalized (two enabled criteria), the sharpness criterion is a `gate` with `threshold = 30` and is **not** triggered (`sub 91.2 ≥ 30`, so `effective_sub == sub`), and the crying criterion is a `gate` with the seeded `threshold = 0` and the seeded contrasting negative `"a calm neutral scene"` (§5.2) — `sub 52.4 ≥ 0`, untriggered, `effective_sub == sub`:

```json
{
  "image_id": 412, "overall": 71.8, "rank": 5,
  "shortlisted": true, "gated": false,
  "criteria": [
    {"criterion_id":"sharpness","type":"technical","metric_key":"sharpness","raw":182.4,
     "sub":91.2,"effective_sub":91.2,"weight_norm":0.50,
     "higher_is_better":true,"threshold":30,"threshold_mode":"gate","triggered":false},
    {"criterion_id":"crying","type":"semantic","raw":0.281,
     "sub":52.4,"effective_sub":52.4,"weight_norm":0.50,
     "prompt_pos":"people crying","prompt_neg":"a calm neutral scene",
     "threshold":0,"threshold_mode":"gate","triggered":false}
  ]
}
```

`overall = 0.50·91.2 + 0.50·52.4 = 71.8`. To illustrate the `penalty` path instead: had the crying criterion been configured `threshold_mode:"penalty"` with `threshold:60`, then since `sub 52.4 < 60` it would trigger, yielding `effective_sub = 52.4 · 0.5 = 26.2` and `overall = 0.50·91.2 + 0.50·26.2 = 58.7` (the image would remain in the shortlist, only down-weighted).

### 6.9 Re-ranking after edits

Steps 2–3 of §6.6 read only cached raws and embeddings. Editing weights, thresholds, or enable flags re-runs normalize → combine → rank in **O(n·criteria)** with **no GPU work**; only adding a new semantic criterion (new prompt) triggers a single text encode, and only new/changed images (by hash) trigger image encoding.

## 7. Models & Techniques

This section specifies the two engines that produce per-criterion raw values: the deterministic OpenCV path for **Technical** criteria and the open-vocabulary **OpenCLIP** path for **Semantic** criteria. Normalization, weighting, and thresholding of these raw values are owned by §3 and are not repeated here.

### 7.1 OpenCV for Technical Metrics

All three classical metrics run CPU-side on the **downscaled preview** (long edge ≈ 1024 px) and are fully deterministic for a given input. They map 1:1 onto the locked formulas:

| Criterion | Formula | OpenCV call | Raw units / direction |
|---|---|---|---|
| **Sharpness** | variance of the Laplacian | `cv2.Laplacian(gray, cv2.CV_64F).var()` | Laplacian-variance; higher = sharper |
| **Exposure / Lighting** | luma `Y = 0.299R + 0.587G + 0.114B`; report mean & median luma + `%clipped_high` / `%clipped_low` | `cv2.cvtColor(..., cv2.COLOR_BGR2GRAY)` (or explicit luma weights) + `np.histogram` | 0–255 luma; clip % is lower-is-better |
| **Contrast (RMS)** | std-dev of grayscale intensity | `gray.std()` | intensity std; higher = more contrast |

```python
gray = cv2.cvtColor(preview_bgr, cv2.COLOR_BGR2GRAY)

sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()           # variance of Laplacian
contrast  = float(gray.std())                                # RMS contrast

luma          = (0.299*R + 0.587*G + 0.114*B)                # float32 array
mean_luma     = float(luma.mean())
median_luma   = float(np.median(luma))
clipped_high  = float((luma >= 250).mean() * 100)            # % bright clip
clipped_low   = float((luma <= 5).mean()   * 100)            # % dark clip
```

These produce raw scalars only. The exposure sub-score (penalize median-luma deviation from a mid-target plus clip percentages), direction inversion, and percentile normalization are applied downstream per §3. Because the math is closed-form, results are cacheable per image hash (§6) and never need recomputation unless the source file changes.

### 7.2 Open-Vocabulary Image–Text Model (OpenCLIP)

Semantic criteria are scored with **OpenCLIP ViT-B/32** (`laion2b_s34b_b79k`), the primary model locked in §1, with the ViT-L/14 (`laion2b_s32b_b82k`) quality toggle and the ONNX Runtime B/32 CPU fallback as the alternates.

**Why zero-shot matching makes arbitrary prompts work without retraining.** CLIP-family models are trained contrastively so that an image encoder and a text encoder project into a *shared* embedding space where matching image/text pairs have high cosine similarity. At inference we encode each image once to a normalized vector `e_img`, and encode every user criterion's text to `e_pos` (and optional `e_neg`). Scoring is pure geometry — `cos(e_img, e_pos)`, or `cos(e_img, e_pos) − cos(e_img, e_neg)` for a negative pair (the dot product of L2-normalized vectors, per §1). Adding a brand-new criterion means encoding one new string; **no labels, no fine-tuning, no model change.** That is precisely why criteria can be user-managed free text.

**Embedding caching.** Image embeddings are the expensive artifact, so they are computed once per image hash and reused across re-runs and across criteria edits (§6, idempotent re-runs). Text embeddings are cheap but cached per prompt-set (keyed by templated-prompt string + model tag) so a 2,000-image run encodes a handful of prompts, not 2,000× the same prompt. Changing weights/thresholds touches neither cache; changing a prompt re-encodes only that prompt's text vector and re-scores from the cached image vectors.

**Prompt-engineering tips.**
- **Templating:** wrap raw criterion text in a caption-like template, e.g. `"a photo of {x}"` → `"a photo of people crying"`. LAION captions are sentence-like, so templated prompts match the training distribution better than bare nouns. Optionally ensemble a few templates and average the text embeddings.
- **Positive/negative pairs:** pair an on-target positive with a contrasting negative (e.g. pos `"people showing sadness"`, neg `"people smiling and laughing"`) to sharpen separation; the subtraction suppresses generically high baseline similarity.
- **Specificity:** concrete phrases ("a genuine smile", "the bride and groom embracing") outperform abstract ones ("emotion", "good moment").

Seed defaults ship as the locked `"people crying"` / `"people showing sadness"` criteria, but any free text is accepted.

### 7.3 Why a Fixed Emotion Classifier (or Any Closed-Set Model) Is Insufficient

A supervised emotion/expression classifier emits probabilities over a **fixed, trained label set** (e.g. {happy, sad, angry, surprise, fear, disgust, neutral}). That breaks the moment criteria become user-defined:

- **It only knows its label set.** Requests like `"the bride and groom together"`, `"a genuine smile"`, `"confetti in the air"`, or `"guests dancing"` are not emotion labels at all — there is no output head for them, so they are unanswerable.
- **Every new criterion needs new data + retraining.** Supporting a new concept means collecting labeled examples, retraining or fine-tuning, validating, and redeploying — impossible for free-text criteria a user invents at runtime.
- **No future-proofing.** Tomorrow's prompt cannot be anticipated by yesterday's label set.

CLIP sidesteps all three: open-vocabulary text means *any* phrase becomes a query vector in the shared space, so the system generalizes to prompts it was never explicitly built for — exactly the requirement for user-managed semantic criteria.

**Limits (motivating the Risks section).** CLIP is strong on coarse scene/concept matching but weaker on **fine-grained distinctions and affect ambiguity** — e.g. genuine vs. posed smiles, tears of joy vs. grief, subtle gaze/identity, counting, and spatial relations. Absolute cosine values are also not calibrated probabilities (hence the fixed-range mapping in §3, not per-batch percentiles, for cosine sims). These failure modes — and mitigations such as negative pairs, ViT-L/14 escalation, and human-in-the-loop review — are addressed in the Risks section.

## 8. Tech Stack

This section enumerates the locked component choices, the role each plays, and the trade-off against the rejected alternative. Every entry is consistent with the Decisions Brief; nothing here re-decides a locked choice.

### 8.1 Component Matrix

| Component | Chosen library | Role | Trade-off / alternative considered |
|---|---|---|---|
| **Frontend framework** | **Vuetify 3 (Vue 3)** SPA, static build served by FastAPI | MD3 component library for the culling UI: thumbnail gallery (`v-row`/`v-img`), results grid (`v-data-table`), criteria editor, score chips/sliders | Genuinely MD3, web-native, single-origin with the API → zero IPC bridge. **Flutter desktop** is more MD3-faithful but forces a Python *sidecar* + platform-channel plumbing for no UX gain on a data-grid app → rejected. **Angular Material / React + MUI** are viable but heavier toolchains and weaker grid↔gallery mapping → rejected. **Material Web Components** are too low-level (more glue) → rejected. |
| **Backend / API** | **FastAPI** (Python 3.11) on `127.0.0.1` | Single local process serving the Vuetify static build *and* the REST/JSON API; orchestrates ingest → decode → score pipeline | Async-native, typed (Pydantic) request/response, OpenAPI for the SPA client. Mandatory Python backend makes a JS/Node server redundant. Flask considered; FastAPI's async + validation win for the streaming/long-run pipeline. |
| **ML runtime (GPU)** | **PyTorch + `open_clip`** | Loads OpenCLIP **ViT-B/32** (`laion2b_s34b_b79k`); encodes image + text to L2-normalized embeddings for cosine scoring | First-class CUDA + fp16 autocast on the 3070; `open_clip` is the canonical loader for the LAION weights. raw `transformers` CLIP considered; `open_clip` matches the exact pretrained tag in the brief and is lighter. |
| **ML runtime (CPU fallback)** | **ONNX Runtime** (fp32, exported B/32) | Drop-in inference path when CUDA is unavailable/insufficient | See §8.2. Keeping the *same* weights exported to ONNX avoids a second training/eval surface. |
| **Classical CV** | **`opencv-python-headless`** | Sharpness (`cv2.Laplacian(...).var()`), RMS contrast (`gray.std()`), luma histogram / clipping % — all on the ≈1024 px preview | `headless` build drops GUI/Qt deps (no display server on a backend) → smaller install, no X11/Qt baggage. scikit-image considered; OpenCV is faster for these primitives. |
| **RAW decode** | **`rawpy` / LibRaw** | Extract embedded JPEG preview (fast path) else `postprocess(half_size=True)`; never full-res decode for scoring | LibRaw is the de-facto RAW engine; `rawpy` is its maintained Python binding covering CR2/CR3, NEF, ARW, RAF, DNG. dcraw CLI shell-out rejected (process overhead, fragile parsing). |
| **Imaging / thumbnails** | **Pillow** | Generate + cache disk thumbnails (`thumb_path` keyed by hash), JPEG decode, resize to preview/long-edge 1024 px | Ubiquitous, stable; `pillow-simd` is an optional drop-in speed-up if thumbnailing becomes a bottleneck. |
| **EXIF** | **`exifread` + `piexif`** | Read `DateTimeOriginal`, camera/lens, orientation → `exif_json`; `piexif` for any write-back | `exifread` is robust on broad/odd tag sets; `piexif` handles structured read/write. Pillow's `_getexif` considered but weaker on RAW/maker-notes. |
| **Persistence** | **SQLite** (stdlib `sqlite3`) | System of record: `runs`, `images`, `results`, `scores`, `criteria_sets`; criteria stored as JSON config | Zero-config, single-file, perfect for a local single-user tool. Postgres rejected (operational overhead for a desktop app). |
| **Task / concurrency** | **FastAPI `BackgroundTasks` + `asyncio` + `ThreadPoolExecutor`** | GPU embedding batches on the main worker; CV metrics + RAW decode + thumbnailing in a CPU thread pool *in parallel* with GPU work (brief §6.5) | No external broker (Celery/Redis) — overkill for a local single-process tool. Progress streamed to the SPA via Server-Sent Events / WebSocket. `ProcessPoolExecutor` is the escalation path if CV becomes CPU-bound. |
| **Packaging** | **`pip` + `venv`** backend; **Vite** build for the SPA (bundled into FastAPI `StaticFiles`); optional **Tauri** wrapper later | One artifact: FastAPI serves the pre-built SPA. Vite is Vue 3's standard bundler. Tauri (native folder picker + desktop window) is **explicitly v1-optional**; no downstream section may depend on it. PyInstaller is the path for a later single-EXE distribution. |

### 8.2 VRAM & Fit Confirmation

**Primary model fit.** The locked primary is OpenCLIP **ViT-B/32** (`laion2b_s34b_b79k`), ~**605 MB** on disk. Loaded in **fp16** at **batch 32 / 224 px**, estimated working-set VRAM is **~1.2–1.8 GB** (weights + activations + text-tower).

```
RTX 3070 budget (8 GB total)
├─ ViT-B/32 fp16 working set     ~1.2–1.8 GB
├─ CUDA context + cuDNN/cuBLAS   ~0.6–1.0 GB (est.)
├─ Windows/desktop reserve       ~0.5–1.0 GB (est.)
└─ FREE for decode/preview bufs  >5 GB  ← ample headroom
```

This leaves **>5 GB free** for RAW decode buffers, preview tensors, and the OS — exactly the headroom rationale in the brief. RAW decode and CV run **CPU-side** (host RAM, not VRAM), so they do not contend with the model for VRAM; only the resized 224 px image batch is uploaded to the GPU.

**Throughput estimate.** At batch 32, 224 px, fp16 on the 3070: **~250–400 img/s (est.)** for embedding. A 2,000-image shoot therefore embeds in roughly **5–8 s of pure GPU time** (est.); end-to-end wall time is dominated by RAW decode + thumbnailing on CPU, which is why those run concurrently with the GPU batches.

**Opt-in quality mode.** Users may toggle OpenCLIP **ViT-L/14** (`laion2b_s32b_b82k`, ~1.7 GB disk, ~**4–5 GB** fp16, batch **16**). It still fits 8 GB but drops to **~40–70 img/s (est.)** — roughly **~5× slower**. Surfaced as a "high-accuracy" switch, not the default.

**CPU-only fallback (detailed).**

1. **Auto-detect.** At startup the device selector checks `torch.cuda.is_available()` **and** queries free VRAM; CUDA is used only if available **and ≥6 GB free** (brief §6.6). Otherwise it falls back automatically. The choice is **user-overridable** in the UI and the resolved `device` is recorded in the `runs` row.
2. **Runtime.** The fallback path runs **ViT-B/32 exported to ONNX, fp32, via ONNX Runtime** on CPU (host RAM; no VRAM). Same weights as the GPU path, so scores are comparable.
3. **Smaller-model option.** B/32 is already the smallest of the three tiers and is the fallback model — there is no need to drop further; the CPU path simply reuses B/32 rather than introducing a fourth model.
4. **Expected slowdown.** CPU inference is **~5–15 img/s (est.)**, i.e. **~20–40× slower** than the GPU path. A 2,000-image shoot moves from seconds to several minutes of inference; the UI must show a progress bar and ETA, and may suggest reducing the embedding set or enabling fewer semantic criteria.
5. **Batching.** ONNX Runtime still batches (smaller effective batch tuned to CPU cores); CV metrics continue to run in the thread pool, so the CPU path is the inference bottleneck, not the CV stage.

## 9. Module / Component Breakdown

The system splits into a Python backend (FastAPI process) and a Vuetify 3 SPA it serves. Modules are organized for clean dependency flow: I/O and data layers at the bottom, scoring in the middle, orchestration and API at the top. The frontend talks to the backend only over the REST/SSE API on `127.0.0.1`.

### 9.1 Backend modules

| Module | Responsibility (one line) | Primary inputs → outputs | Depends on |
|---|---|---|---|
| `ingest.scanner` | Recursively enumerate a folder; filter to JPEG + RAW (CR2/CR3, NEF, ARW, RAF, DNG); compute idempotency hash (path+size+mtime). | folder path → list of `FileRef{path, hash, ext}` | — |
| `decoder` | Decode to a scoring-ready image: embedded JPEG preview for RAW (fast path) else `postprocess(half_size=True)`; never full-res. Produce 1024px-long-edge preview + cached thumbnail. | `FileRef` → `np.ndarray` preview (BGR) + `thumb_path` | `ingest.scanner` |
| `exif` | Read `DateTimeOriginal`, camera/lens, orientation via `exifread`/`piexif`; serialize to `exif_json`. | file bytes → `exif_json` dict | — |
| `criteria.repository` | CRUD + persistence of criteria sets; validate the `criteria_json` schema; JSON file import/export; snapshot active set per run. | UI/JSON config → persisted `criteria_sets` rows, validated `Criterion[]` | `persistence.db` |
| `scoring.engine` (router) | Per criterion, dispatch by `type` (technical→cv, semantic→clip); assemble per-image `raw_value` map; orchestrate cache reuse. | `Criterion[]` + previews → `{image_id: {criterion_id: raw_value}}` | `cv_scorers`, `semantic_scorer`, `persistence.db` |
| `cv_scorers` | Deterministic OpenCV metrics on the preview: sharpness (Laplacian var), exposure (luma mean/median + %clip), contrast (RMS std). | preview ndarray → raw metric floats | `decoder` |
| `semantic_scorer` | OpenCLIP ViT-B/32 (`laion2b_s34b_b79k`) wrapper; batch-encode images (batch 32), encode templated prompts, cosine/neg-pair scoring; embedding cache keyed by hash and prompt-set. Auto ONNX-CPU fallback. | previews + prompts → cos scores; cached `e_img`/`e_pos` | `decoder`, `criteria.repository` |
| `normalizer` | Apply locked normalization: per-batch p5/p95 clip for CV metrics, fixed calibrated ranges for cosine; apply `higher_is_better` inversion → `sub_score` 0–100. | raw values + `Criterion[]` → `sub_score[]` | `scoring.engine` |
| `ranker` | Normalize enabled weights to sum 1, compute `overall`; apply gate/penalty thresholds; produce shortlist + locked tie-break ordering. | `sub_score[]` + weights → `scores` rows (`overall`, `shortlisted`, `rank`) | `normalizer`, `exif` |
| `jobs.manager` | Run lifecycle + progress; spawn worker pool (CV CPU-parallel with GPU batches); device selection (CUDA ≥6 GB free else ONNX); emit progress events. | run request → progress stream, completion | all scoring modules, `persistence.db` |
| `persistence.db` | SQLite system of record (`runs`, `images`, `results`, `scores`, `criteria_sets`); migrations; hash-keyed cache lookups. | model objects ↔ SQLite | — |
| `export` | Emit shortlist (CSV/JSON), per-criterion score tables, and criteria-set JSON. | `scores`/`results` → files | `persistence.db` |
| `api` (FastAPI) | REST + SSE endpoints; serve static SPA; validate payloads (Pydantic). | HTTP → JSON / event stream | `jobs.manager`, `criteria.repository`, `export` |

**Key API surface:** `POST /runs` (start), `GET /runs/{id}/progress` (SSE), `GET /runs/{id}/scores`, CRUD `/criteria-sets`, `POST /criteria-sets/import`, `GET /export/{id}`, `GET /thumbs/{hash}`.

### 9.2 Frontend modules (Vuetify 3 / Vue 3)

| Module | Responsibility | Inputs → outputs | Depends on |
|---|---|---|---|
| `views/` | Screens: FolderPicker, CriteriaEditor, RunProgress, ResultsGallery, ImageDetail. | store state → rendered MD3 UI | stores, `theme` |
| `stores/criteria` (Pinia) | Hold/edit criteria set; weight/threshold/prompt edits; import-export triggers. | API ↔ reactive `Criterion[]` | `api-client` |
| `stores/results` (Pinia) | Run progress, scores, shortlist filtering/sorting; per-criterion score columns. | API/SSE ↔ reactive results | `api-client` |
| `theme/md3` | Material Design 3 tokens, color roles, typography fed into Vuetify theme config. | tokens → Vuetify theme | — |
| `api-client` | Typed fetch wrapper; SSE subscription; error normalization. | HTTP ↔ store calls | — |

### 9.3 Suggested directory tree

```text
photo-selector/
├─ backend/
│  ├─ app/
│  │  ├─ api/            # FastAPI routers, Pydantic schemas, static mount
│  │  ├─ ingest/         # scanner.py
│  │  ├─ decode/         # decoder.py, thumbnail.py
│  │  ├─ meta/           # exif.py
│  │  ├─ criteria/       # repository.py, schema.py, io_json.py
│  │  ├─ scoring/        # engine.py, cv_scorers.py, semantic_scorer.py,
│  │  │                  # normalizer.py, ranker.py
│  │  ├─ jobs/           # manager.py, device.py, progress.py
│  │  ├─ persistence/    # db.py, models.py, migrations/
│  │  └─ export/         # export.py
│  ├─ models/            # cached OpenCLIP / ONNX weights
│  ├─ cache/             # thumbs/, embeddings/
│  └─ tests/
├─ frontend/
│  └─ src/
│     ├─ views/
│     ├─ stores/         # criteria.ts, results.ts
│     ├─ theme/          # md3 tokens
│     └─ api/            # api-client.ts
└─ data/                 # app.sqlite
```

**Dependency direction:** `persistence` and `decoder` are leaf layers; `scoring.*` depends on them; `jobs.manager` orchestrates; `api` is the only outward-facing edge. The frontend depends solely on `api-client`, keeping the SPA decoupled from backend internals.

## 10. Phased Roadmap

This roadmap sequences delivery from a bare pipeline skeleton to a fully user-configurable culling tool. The guiding principle: **prove the end-to-end pipeline on fixed criteria before building any criteria-editing UI**. Every phase ships something runnable on the RTX 3070 baseline. Phases assume the LOCKED stack (FastAPI + `open_clip` ViT-B/32 `laion2b_s34b_b79k`, OpenCV CV metrics, Vuetify 3 SPA, SQLite) and the LOCKED scoring math (robust p5/p95 normalization for CV metrics, fixed-range calibration for cosine sims, enabled-only weight normalization).

### Smallest Useful First Version (SUFV)

The smallest thing a working event photographer would actually use is **Phase 1 (MVP)**: point the tool at a shoot folder, click *Run*, and get back a ranked grid where the top images are sharp, well-exposed, contrasty, and match the two seeded emotion prompts ("people crying", "people showing sadness"). No editing, no toggles, no persistence beyond the run — just a trustworthy ranking that proves the model + CV + normalization + tie-break chain produces sane order on real RAW/JPEG. Phase 0 alone is *not* useful (no scoring); Phase 1 is the floor.

### Phase 0 — Skeleton

**Goals:** Stand up the deployment topology and prove ingest/decode/thumbnail on real shoot folders. No scoring.

**Deliverables:**
- Single FastAPI process serving the built Vuetify SPA + REST API on `127.0.0.1`.
- Folder ingest: recursive enumeration, supported-extension filter (JPEG + CR2/CR3/NEF/ARW/RAF/DNG), per-file hash (path+size+mtime).
- RAW decode path: `rawpy` embedded-JPEG preview fast path, `postprocess(half_size=True)` fallback; never full-res.
- Thumbnail generation cached to disk by hash; `images` table populated; EXIF (`DateTimeOriginal`, camera/lens/orientation) into `exif_json`.
- UI shell: app bar, folder-path input, thumbnail gallery grid, scan progress.

**Milestones / exit criteria:** A 1,000-image mixed JPEG+RAW folder enumerates, decodes, and renders thumbnails with no full-res decodes; re-scanning the same folder reuses cached thumbnails (idempotent).

### Phase 1 — MVP (Fixed Seed Criteria)

**Goals:** Prove the full scoring pipeline end-to-end on hardcoded criteria.

**Deliverables:**
- Five FIXED criteria, hardcoded weights: 3 technical (sharpness = var-of-Laplacian, exposure = luma histogram + clipping, contrast = RMS) + 2 semantic ("people crying", "people showing sadness") via ViT-B/32, batch 32, 224px.
- CV metrics on 1024px previews (CPU, parallel with GPU batches).
- LOCKED normalization: p5/p95 robust scaling for CV metrics; fixed `[0.15, 0.40]` cosine calibration; `higher_is_better` inversion for blur/clipping.
- Weighted `overall` (enabled-only normalization, here all enabled) + LOCKED tie-break chain (overall → sharpness → semantic → `DateTimeOriginal` → filename).
- Ranked results grid: thumbnail + overall score, sorted; *Run* button with progress.

**Milestones / exit criteria:** Batch run over 1,000+ images completes on the 3070 within target throughput; top-ranked images are visibly sharp/exposed and emotionally on-prompt; ranking is deterministic across re-runs on identical input.

### Phase 2 — Tuning + Persistence

**Goals:** Let users tune the fixed criteria and persist/inspect results.

**Deliverables:**
- Per-criterion **weight sliders** + **enable/disable toggles** (still the 5 fixed criteria); re-scores from cache without re-decoding.
- SQLite system of record: `runs` (with `criteria_json` snapshot), `results`, `scores`; idempotent re-runs reuse cached embeddings + CV metrics.
- Per-image **score breakdown** panel (raw value + sub-score per criterion).
- CSV/JSON export of the ranked shortlist.

**Milestones / exit criteria:** Disabling a criterion re-normalizes remaining weights to sum to 1 and re-ranks instantly from cache (no re-decode); a re-opened run shows identical scores from DB.

### Phase 3 — Full User-Managed Criteria

**Goals:** Deliver the core promise: USER-MANAGED, not hardcoded, criteria.

**Deliverables:**
- Add/edit/delete criteria dialogs; criteria as the LOCKED `criteria_json` document.
- Free-text **semantic criteria** (any prompt), positive + optional negative prompt (`cos(e_img,e_pos) − cos(e_img,e_neg)`, fixed `[−0.1, 0.2]` clip); per-prompt embedding cache.
- Per-criterion **direction**, **threshold**, and **threshold_mode** (`gate` excludes + flags; `penalty` applies `*0.5`).
- Criteria sets persisted in `criteria_sets`; **JSON config import/export** for sharing/versioning profiles.

**Milestones / exit criteria:** A user creates a brand-new free-text semantic criterion, sets it to `gate`, runs, and gated images are excluded-but-flagged; a criteria set round-trips through JSON export/import unchanged.

### Phase 4 — Performance, Scale, Packaging, Hardening

**Goals:** Production-grade robustness at thousands of frames; ship it.

**Deliverables:**
- Large-batch streaming ingest (bounded memory), embedding/CV cache tuning, optional content-hash mode.
- ViT-L/14 opt-in high-accuracy toggle (batch 16); auto device selection + **ONNX Runtime CPU fallback** polish.
- WCAG/MD3 accessibility hardening (keyboard nav, contrast, ARIA on the grid).
- Packaged distributable; optional Tauri wrapper for native folder picker (NOT a dependency); optional **XMP sidecar write-back** (ratings/labels) for Lightroom round-trip.

**Milestones / exit criteria:** A 5,000-image shoot runs within memory budget on 8 GB VRAM; CPU-only machine completes via ONNX fallback; accessibility audit passes; XMP write-back is read by Lightroom.

### Summary

| Phase | Theme | Criteria model | Key exit gate |
|---|---|---|---|
| 0 | Skeleton | none (no scoring) | thumbnails + idempotent scan |
| 1 (SUFV) | MVP pipeline | 5 fixed, hardcoded weights | deterministic ranked grid on 1k imgs |
| 2 | Tuning + persistence | 5 fixed, adjustable | cache re-score + DB-backed runs |
| 3 | User-managed | full add/edit/delete + free-text | gate/penalty + JSON profile round-trip |
| 4 | Scale + ship | unchanged | 5k imgs, CPU fallback, a11y, packaging |

## 11. Testing & Validation

The goal of this layer is to prove two things on **real event photos**: (a) the ranking surfaces the keepers a photographer would actually pick, and (b) each criterion scores what it claims to. Tests are split into ground-truth rank quality, per-scorer unit tests, semantic validation, math regression, performance, and UI/accessibility — plus a calibration loop that closes back onto the locked normalization/weighting math (§3).

### 11.1 Ground-truth dataset

Collect 5–10 past shoots (≥2,000 frames total) spanning the target distribution: ceremonies, low light, action, mixed JPEG + RAW (CR3/NEF/ARW/RAF/DNG). For each shoot the photographer labels a binary **keeper/reject** and, on a 50–100 frame subset, an **ordinal rank** (their delivery order). Store as a sidecar fixture, never in the app DB:

```jsonc
// fixtures/groundtruth/<shoot_id>.json
{ "shoot_id": "wedding_2024_05",
  "keepers": ["IMG_0412.CR3", "IMG_0588.CR3"],
  "rejects": ["IMG_0001.CR3"],
  "ranked_subset": ["IMG_0588.CR3", "IMG_0412.CR3", "..."] }  // best→worst
```

A run executes the full pipeline (§6) against the shoot folder, then compares `scores.shortlisted`/`rank` against the labels. Photographer labels are the oracle — we never auto-relabel.

### 11.2 Rank-quality metrics

Computed per shoot and macro-averaged. N = keeper count for that shoot; K sweeps {N/2, N, 2N}.

| Metric | Definition | Pass bar (initial) |
|---|---|---|
| Precision@K | keepers in top-K / K | ≥ 0.70 @ K=N |
| Recall@N | keepers in top-N / total keepers | ≥ 0.75 |
| nDCG@K | DCG(rel=1 for keeper)/IDCG | ≥ 0.80 |
| Spearman ρ | tool rank vs `ranked_subset` | ≥ 0.55 |

Bars are tracked over time, not hard gates day one — they are the regression baseline the calibration loop (§11.7) must not degrade.

### 11.3 CV scorer unit tests

Deterministic fixtures with **expected ordering**, asserting the §2 formulas behave monotonically. Generate synthetically so ground truth is exact:

```python
def test_sharpness_ordering():
    sharp = checkerboard(512)
    blurred = [cv2.GaussianBlur(sharp, (0,0), s) for s in (1,3,7)]
    v = [cv2.Laplacian(g, cv2.CV_64F).var() for g in [sharp,*blurred]]
    assert v == sorted(v, reverse=True)         # sharper → higher var

def test_exposure_clipping():
    dark = np.full((256,256), 2, np.uint8)
    assert pct_clipped_low(dark) > 0.9          # ≤5 luma
def test_contrast_rms():
    assert flat_gray.std() < midtone_ramp.std() # RMS contrast
```

Cover: blur sweep, under/over-exposed (median luma + `%clipped_high`/`%clipped_low`), flat vs ramped contrast. Run on the 1024px-long-edge preview to match production.

### 11.4 Semantic validation

Per default prompt ("people crying", "people showing sadness") and any added prompt, curate a small **positive set** (true matches) and **hard-negative set** (neutral/smiling faces, crowds). Encode with the locked ViT-B/32 `laion2b_s34b_b79k`, compute `cos(e_img, e_pos)` (or the pos−neg difference for negative-pair criteria, §1), and:

- Plot **ROC** and report **AUC** per prompt; require AUC ≥ 0.80 before a default prompt ships.
- Derive the calibration window: the §3 fixed `[0.15, 0.40]` cosine range and the `[-0.1, 0.2]` negative-pair window are validated/re-fit here against the positive/negative score distributions, picking the threshold at the ROC knee (max Youden's J).
- Snapshot embeddings for a fixed image+prompt pair as a **golden test** so model/version drift is detected (cosine must match to 1e-4).

### 11.5 Normalization & weighting regression tests

Pure-function tests on §3 math, no models:

```python
def test_percentile_norm():           # 5/95 clip → 0..100
    assert norm([..outliers..])[mid] ≈ expected
def test_direction_invert():          # higher_is_better=False → 100-sub
def test_weight_renorm_drops_disabled():  # enabled weights sum to 1
def test_gate_vs_penalty():           # gate flags+excludes; penalty *=0.5
def test_tiebreak_chain():            # overall→sharp→semantic→DateTimeOriginal→filename
def test_cosine_fixed_range():        # CLIP sims use [0.15,0.40], not p5/p95
```

These guard the locked behavior so calibration only moves config values, never the formulas.

### 11.6 Performance / throughput

On a representative ~1,000-image RAW+JPEG folder, RTX 3070 8 GB:

- Assert end-to-end throughput in the §1 envelope (~250–400 img/s embedding, batch 32) and peak VRAM < 6 GB (headroom for RAW buffers).
- Assert the embedded-JPEG-preview fast path is exercised and full-res decode never occurs (§6.2).
- Assert idempotent re-run with unchanged hashes skips decode/embed and only re-applies weights (§6.7) — should complete in seconds.
- Verify ONNX CPU fallback engages when CUDA is absent (correctness, not speed).

### 11.7 Calibration loop

A scripted optimizer tunes **config only** (per-criterion `weight`, `threshold`, `threshold_mode`, cosine windows) against §11.1 ground truth, maximizing macro nDCG@N subject to Recall@N ≥ bar. Grid/coordinate search is sufficient given few criteria. Output is a versioned `criteria_set` JSON (§5) committed to fixtures; re-running §11.2 on it must meet or beat the prior baseline or the change is rejected.

### 11.8 UI / accessibility (Vuetify 3, MD3)

- **Keyboard nav:** full gallery/shortlist operable without mouse (arrow/tab traversal, accept/reject hotkeys); CI check via Playwright tab-order assertions.
- **Contrast audit:** axe-core + Lighthouse in CI; all text/controls meet WCAG 2.1 AA (≥4.5:1), thumbnail score overlays included.
- **Screen reader:** scores and gated/penalized states exposed via ARIA labels; smoke-test with NVDA on the criteria editor and results table.

## 12. Risks & Edge Cases

The scoring pipeline (Sections 1–3) produces deterministic numbers, but those numbers describe a noisy, subjective domain. The table below enumerates the failure modes most likely to surface in real event shoots and the concrete mitigation each one demands. Every mitigation maps to a feature that downstream sections must surface in the Vuetify SPA or honor in the backend.

| Risk / Edge case | Impact | Mitigation |
|---|---|---|
| **CLIP false matches / prompt sensitivity** — open-vocabulary semantics are brittle; "a person crying" can fire on laughing, squinting, or rain-on-face frames, and tiny prompt edits shift the ranking. | A semantic criterion silently mis-ranks the shortlist; users lose trust. | Use the **templated positive prompt** (`"a photo of {x}"`) plus an **optional negative prompt** per criterion (Section 1). Encourage **prompt-pair tuning** in the UI with a live preview gallery. Cache embeddings per prompt-set so iteration is cheap. Display the **raw cosine** and **calibrated 0–100 sub-score** side by side so users see absolute confidence, not just rank. |
| **Tears of joy vs. distress** — visually near-identical faces with opposite meaning; CLIP cannot reliably separate them from the face crop alone. | The "people showing sadness" default surfaces a delighted bride; a celebratory crowd is culled into a grief shortlist. | Ship the seeded criteria as **pos/neg pairs**: `prompt_pos="people crying from sadness, grief"`, `prompt_neg="people crying tears of joy, happy, laughing"`, scored as `cos(e_img,e_pos) − cos(e_img,e_neg)` (Section 1). Add **context-disambiguating phrasing** in templates ("a candid photo of {x} at an event"). **Surface low-confidence rows** (negative-pair score near the `[−0.1, 0.2]` midpoint) with a warning chip, and route them to **human-in-the-loop review** rather than auto-trusting the rank. |
| **Occluded / multi-face / no-face images** for people-centric prompts | Group shots, back-of-head frames, or empty venue shots score arbitrarily on emotion criteria; full-frame embeddings dilute a single relevant face. | CLIP scores the **whole-image embedding** (Section 1) — document that emotion criteria are **scene-level, not per-face**, so a crowd of mixed expressions yields a blended score. Flag images whose semantic score is **near the calibrated floor** as "no clear subject" and let users **down-weight or disable** the criterion for shoots without consistent subjects. Optional future: face-presence pre-filter, but v1 leans on human review. |
| **Threshold ↔ weight interaction** — a strict `gate` threshold wipes the entire shortlist; one over-weighted criterion dominates `overall`. | User sees **0 results** or a ranking driven by a single metric, and assumes the tool is broken. | Weights are **normalized to sum to 1 across enabled criteria only** (Section 3), so disabling a criterion auto-rebalances. Provide a **gate preview** that shows how many images each gate would exclude *before* applying. Ship **sane defaults** (moderate thresholds, `penalty` mode preferred over `gate`). Implement a **"0-results guardrail"**: if a run gates everything, surface a banner offering to relax gates to `penalty` or show the top-N gated images flagged "gated". |
| **Large-batch performance / memory** — thousands of RAW files in one shoot | Long wall-clock time, RAM/VRAM pressure, perceived hang with no feedback. | Embed in **GPU batches of 32 (B/32) / 16 (L/14)** with CV metrics on CPU in parallel (Section 6). Score on **downscaled previews / embedded RAW JPEGs** (Section 2, 6) — never full-res. **Cache embeddings, CV metrics, and thumbnails by hash** for idempotent re-runs (Section 6). **Stream progress** over the API with a live counter and a **cancel** control; never block the UI on the full batch. |
| **RAW decode failures / corrupt files / mixed formats** | `rawpy`/LibRaw throws on a truncated CR3 or an unsupported variant; one bad file aborts the run. | Wrap each decode in a **try/except**: prefer the **embedded JPEG preview**, fall back to `postprocess(half_size=True)`, and on total failure **skip the file, log it, and continue** (Section 6). Record skipped files in a per-run **"unprocessed" list** shown in the UI with the error reason. Hash-based enumeration tolerates **mixed JPEG + RAW** folders natively. |
| **GPU OOM / no-GPU machine** | CUDA OOM mid-run, or the tool refuses to start without a GPU. | **Device auto-selection** (Section 6): CUDA only if ≥6 GB free, else automatic **ONNX Runtime CPU** fallback (Section 1, 4), user-overridable. B/32 fits 8 GB with >5 GB headroom by design; if OOM still occurs, **halve batch size and retry** before falling back to CPU. Warn that CPU is **~20–40× slower** and surface an ETA. |
| **Subjectivity / over-trust of automated scores** | Photographers treat the rank as ground truth and miss the keeper the model under-rated. | Frame the output as a **ranked shortlist, not a verdict**. Always show **per-criterion sub-scores** and let users **re-weight, re-threshold, and re-score from cache** instantly (Section 6). Keep humans **in the editing loop** (see below). |
| **Color/exposure metrics misfiring on stylized images** — silhouettes, low-key, high-key, intentional crush | A dramatic backlit silhouette is penalized as "underexposed"; a high-key portrait reads as "clipped". | Exposure penalizes **median-luma deviation and clipping %** (Section 2) — document this assumes conventional exposure. Let users **disable or down-weight** technical criteria per shoot, set `threshold_mode = penalty` instead of `gate`, and **save the profile** to a `criteria_set` (Section 5). Per-batch percentile normalization (Section 3) self-calibrates to a consistently stylized shoot, softening false penalties. |

### Human-in-the-loop philosophy

Every automated decision in this tool is **advisory and reversible**. The scores narrow hundreds-to-thousands of frames down to a reviewable shortlist, but the photographer makes the final call — which is why the UI always exposes per-criterion sub-scores, flags low-confidence semantic matches, and lets users re-weight and re-score from cache in seconds. When the model is uncertain (negative-pair scores near zero, gated images, decode failures), the system **surfaces the ambiguity rather than hiding it**, treating those frames as candidates for human attention instead of silently dropping them. The goal is to make a fast culling pass trustworthy by being transparent about what it does not know.

## 13. AI Criteria Suggestion (from a sample photo)

A setup accelerator: the user uploads **one representative frame** and the system proposes a starter set of criteria, so a photographer doesn't have to invent prompts from a blank slate. Suggestions are advisory — nothing is added until the user picks them and saves.

### 13.1 Why zero-shot, not a caption generator

The locked semantic model (§0.1) is **OpenCLIP — an image↔text matcher, not a generative captioner**. So "AI analysis" is implemented as **zero-shot ranking**: the uploaded image is embedded once, then cosine-scored against a curated **candidate library** of event-photography prompts (emotion / moments / people / composition). The best matches become ready-to-add **semantic** criteria. This reuses the existing CLIP backend with **no new heavy dependency**, stays fully **offline**, and degrades to the deterministic stub backend for tests. (A generative VLM such as BLIP/LLaVA could later produce free-form prompts; it is deliberately out of scope to keep the stack locked and the footprint small.)

### 13.2 Flow

1. **Upload** one image (JPEG/RAW) in the Criteria screen → `POST /api/suggest-criteria` (multipart).
2. Backend decodes to a preview (`decode_upload`, reusing the §0.6 RAW/JPEG path), embeds it with CLIP, and scores it against the cached candidate-library text embeddings.
3. Returns the **top-K semantic** suggestions (each shaped as an addable criterion: `prompt_pos`, optional contrasting `prompt_neg`, default `weight`/`direction`/`threshold_mode`, plus a 0–100 `confidence` from the §6.4 cosine calibration) **and** three **recommended technical** criteria carrying the image's measured CV readings (sharpness, exposure, contrast).
4. Suggestions already present in the active set are **deduplicated** by name/prompt.
5. The user ticks the ones to keep → they merge into the working criteria document → **Save** persists via the normal `PUT /criteria-sets/{id}` validation path. No special mutation endpoint; suggestions are just pre-filled criteria.

### 13.3 Module & API additions

- `app/suggest/suggester.py` — `CANDIDATE_LIBRARY` + `suggest_from_image(image, existing_names, existing_prompts, top_k)`; candidate text embeddings cached per model tag.
- `app/decode/decoder.py` — `decode_upload(filename, data)` (in-memory JPEG/PNG fast path; RAW via temp file → existing decode path).
- `api` — `POST /api/suggest-criteria` (file upload, optional `set_id`, `top_k`).
- Frontend — a **"Suggest from photo"** dialog in the Criteria view: upload + preview, confidence-ranked checklist (semantic + technical), and "Add selected".

### 13.4 Limits & guardrails

CLIP confidence is **relative, not calibrated truth** — the dialog shows a confidence % and (per §12) the same tears-of-joy-vs-distress ambiguity applies, so suggestions are a starting point to edit, not a final set. If the real model isn't installed (stub backend active), the UI warns that semantic matches aren't meaningful; technical suggestions (pure CV) remain valid. Suggestions never auto-apply, never overwrite existing criteria, and respect the §5.4 weight/threshold contracts.
