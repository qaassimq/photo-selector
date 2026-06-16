"""Import/export of criteria sets as plain JSON files (plan §5.5).

Import runs through full schema validation and the migration ladder, and
regenerates the set id (and any colliding criterion ids) so an imported profile
never clobbers an existing one.
"""
from __future__ import annotations

import json
import uuid
from typing import Any

from .schema import CriteriaSet, migrate_document, new_id


def export_set(cset: CriteriaSet) -> dict[str, Any]:
    """Return the §5.3 JSON shape verbatim (without internal set id)."""
    return cset.model_dump(mode="json")


def export_set_json(cset: CriteriaSet, indent: int = 2) -> str:
    return json.dumps(export_set(cset), indent=indent)


def import_document(doc: dict[str, Any], *, regenerate_ids: bool = True) -> CriteriaSet:
    """Validate + migrate an externally authored document into a CriteriaSet."""
    doc = migrate_document(dict(doc))
    cset = CriteriaSet.model_validate(doc)
    if regenerate_ids:
        for c in cset.criteria:
            c.id = new_id()
    return cset


def import_json(text: str, *, regenerate_ids: bool = True) -> CriteriaSet:
    return import_document(json.loads(text), regenerate_ids=regenerate_ids)
