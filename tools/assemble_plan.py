"""Assemble the workflow output JSON into IMPLEMENTATION_PLAN.md."""
import json
import re
import sys
from pathlib import Path

SRC = Path(sys.argv[1])
OUT = Path(sys.argv[2])

data = json.loads(SRC.read_text(encoding="utf-8"))
result = data["result"]
brief = result["brief"]
order = result["order"]
sections = result["sections"]

# Strip any pre-amble before the first markdown heading in the brief.
m = re.search(r"^##\s", brief, flags=re.MULTILINE)
if m:
    brief = brief[m.start():]
# Demote brief headings one level (## -> ###) so it nests under a top section.
brief_body = re.sub(r"^(#+)", r"#\1", brief, flags=re.MULTILINE)

TITLE_KEYS = {
    "overview": "Overview & Goals",
    "scope": "Scope & Assumptions",
    "architecture": "Architecture",
    "uiux": "UI/UX Design (Material Design 3)",
    "criteria": "Criteria System",
    "scoring": "Scoring Engine",
    "models": "Models & Techniques",
    "techstack": "Tech Stack",
    "modules": "Module / Component Breakdown",
    "roadmap": "Phased Roadmap",
    "testing": "Testing & Validation",
    "risks": "Risks & Edge Cases",
}

parts = []
parts.append("# Photo Culling Tool — Technical Implementation Plan\n")
parts.append(
    "> An offline, local-first assistant that scores and shortlists the strongest images "
    "from a single event shoot using user-managed technical (classical CV) and semantic "
    "(open-vocabulary CLIP) criteria.\n"
)
parts.append("\n**Status:** Plan v1 · **Production target:** RTX 3070 (8 GB VRAM), Windows 11 · "
             "**Stack:** FastAPI + PyTorch/OpenCLIP + OpenCV backend, Vuetify 3 (MD3) frontend\n")

# Table of contents
parts.append("\n## Table of Contents\n")
parts.append("- [0. Locked Technical Decisions (Source of Truth)](#0-locked-technical-decisions-source-of-truth)")
for i, key in enumerate(order, start=1):
    title = TITLE_KEYS.get(key, key.title())
    anchor = f"{i}-" + re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    parts.append(f"- [{i}. {title}](#{anchor})")
parts.append("")

# Section 0: the locked decisions brief
parts.append("## 0. Locked Technical Decisions (Source of Truth)\n")
parts.append("_These decisions are referenced by every section below. Build to these unless a "
             "later revision supersedes them._\n")
parts.append(brief_body.strip())
parts.append("")

# Sections 1..12 in order (each already begins with its own "## N. Title")
for key in order:
    body = sections.get(key, f"## (MISSING: {key})").strip()
    parts.append(body)
    parts.append("")

OUT.write_text("\n".join(parts), encoding="utf-8")
words = sum(len(p.split()) for p in parts)
print(f"Wrote {OUT} ({OUT.stat().st_size} bytes, ~{words} words, {len(order)+1} top-level sections)")
