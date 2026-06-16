"""Pydantic request/response models for the REST API."""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel

from ..criteria.schema import CriteriaSet


class RunRequest(BaseModel):
    folder_path: str
    criteria_set_id: Optional[str] = None


class CreateSetRequest(BaseModel):
    document: CriteriaSet


class ScanPreviewRequest(BaseModel):
    folder_path: str
