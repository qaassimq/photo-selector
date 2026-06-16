"""Canonical criterion data model and validation (plan §5.1).

Field names here are authoritative and reused verbatim by the scoring and API
layers. ``direction`` is the single source of truth for the "higher is better"
sense; scoring derives ``higher_is_better := direction == "higher"``.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Literal, Optional

from pydantic import BaseModel, Field, model_validator

CriterionType = Literal["technical", "semantic"]
Direction = Literal["higher", "lower"]
ThresholdMode = Literal["gate", "penalty"]
MetricKey = Literal["sharpness", "exposure", "contrast"]

CURRENT_SCHEMA_VERSION = 1

# Allowed `params` keys per technical metric (plan §5.1).
ALLOWED_PARAMS: dict[str, set[str]] = {
    "sharpness": set(),
    "exposure": {"mid_target", "clip_high", "clip_low"},
    "contrast": set(),
}


def now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def new_id() -> str:
    return "c-" + uuid.uuid4().hex[:10]


class Criterion(BaseModel):
    id: str = Field(default_factory=new_id)
    name: str
    type: CriterionType
    enabled: bool = True
    # Stored pre-normalized in (0, 1]; UI 0-100 slider divides by 100 (plan §5.4).
    weight: float = Field(gt=0.0, le=1.0)
    direction: Direction = "higher"
    # Compared against the NORMALIZED sub-score [0,100]; 0 == thresholding off (plan §5.2).
    threshold: float = Field(ge=0.0, le=100.0, default=0.0)
    threshold_mode: ThresholdMode = "penalty"
    # technical-only
    metric_key: Optional[MetricKey] = None
    params: dict = Field(default_factory=dict)
    # semantic-only
    prompt_pos: Optional[str] = None
    prompt_neg: Optional[str] = None
    created_at: str = Field(default_factory=now_iso)
    updated_at: str = Field(default_factory=now_iso)

    @model_validator(mode="after")
    def _validate_type_fields(self) -> "Criterion":
        if not self.name or not self.name.strip():
            raise ValueError("name must be non-empty")
        if self.type == "technical":
            if self.metric_key is None:
                raise ValueError("technical criterion requires metric_key")
            allowed = ALLOWED_PARAMS[self.metric_key]
            unknown = set(self.params) - allowed
            if unknown:
                raise ValueError(f"unknown params for {self.metric_key}: {sorted(unknown)}")
        else:  # semantic
            if not self.prompt_pos or not self.prompt_pos.strip():
                raise ValueError("semantic criterion requires non-empty prompt_pos")
            if self.prompt_neg is not None and not self.prompt_neg.strip():
                raise ValueError("prompt_neg must be null or non-empty")
        return self

    @property
    def higher_is_better(self) -> bool:
        return self.direction == "higher"

    @property
    def uses_negative(self) -> bool:
        return self.type == "semantic" and bool(self.prompt_neg and self.prompt_neg.strip())


class CriteriaSet(BaseModel):
    schema_version: int = CURRENT_SCHEMA_VERSION
    name: str
    criteria: list[Criterion] = Field(default_factory=list)

    @model_validator(mode="after")
    def _unique_names(self) -> "CriteriaSet":
        seen: set[str] = set()
        for c in self.criteria:
            key = c.name.strip().lower()
            if key in seen:
                raise ValueError(f"duplicate criterion name (case-insensitive): {c.name!r}")
            seen.add(key)
        return self

    @property
    def enabled(self) -> list[Criterion]:
        return [c for c in self.criteria if c.enabled]


def migrate_document(doc: dict) -> dict:
    """Upgrade an older criteria document to the current schema_version.

    v0 -> v1: add `threshold_mode` defaulting to "penalty".
    """
    version = int(doc.get("schema_version", 0))
    if version > CURRENT_SCHEMA_VERSION:
        raise ValueError(
            f"criteria document schema_version {version} is newer than supported "
            f"({CURRENT_SCHEMA_VERSION}); upgrade the application"
        )
    if version < 1:
        for c in doc.get("criteria", []):
            c.setdefault("threshold_mode", "penalty")
        doc["schema_version"] = 1
    return doc
