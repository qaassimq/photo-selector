"""Unit tests for the criteria schema, defaults, repository, and import/export (plan §5)."""
import pytest
from pydantic import ValidationError

from app.criteria.defaults import default_criteria_set
from app.criteria.io_json import export_set, import_document
from app.criteria.repository import CriteriaRepository
from app.criteria.schema import CriteriaSet, Criterion, migrate_document


# --- schema validation ------------------------------------------------------
def test_default_set_is_valid_and_complete():
    cset = default_criteria_set()
    assert len(cset.criteria) == 5
    names = {c.name for c in cset.criteria}
    assert "People crying" in names and "Showing sadness" in names
    assert sum(1 for c in cset.criteria if c.type == "technical") == 3


def test_technical_requires_metric_key():
    with pytest.raises(ValidationError):
        Criterion(id="x", name="x", type="technical", weight=0.5)


def test_semantic_requires_prompt_pos():
    with pytest.raises(ValidationError):
        Criterion(id="x", name="x", type="semantic", weight=0.5)


def test_weight_bounds_enforced():
    with pytest.raises(ValidationError):
        Criterion(id="x", name="x", type="technical", metric_key="sharpness", weight=0)
    with pytest.raises(ValidationError):
        Criterion(id="x", name="x", type="technical", metric_key="sharpness", weight=1.5)


def test_unknown_params_rejected():
    with pytest.raises(ValidationError):
        Criterion(id="x", name="x", type="technical", metric_key="sharpness",
                  weight=0.5, params={"bogus": 1})


def test_duplicate_names_rejected():
    c1 = Criterion(id="1", name="Dup", type="technical", metric_key="sharpness", weight=0.5)
    c2 = Criterion(id="2", name="dup", type="technical", metric_key="contrast", weight=0.5)
    with pytest.raises(ValidationError):
        CriteriaSet(name="s", criteria=[c1, c2])


def test_higher_is_better_derives_from_direction():
    c = Criterion(id="x", name="x", type="technical", metric_key="exposure", weight=0.5, direction="lower")
    assert c.higher_is_better is False


# --- migration --------------------------------------------------------------
def test_migration_v0_adds_threshold_mode():
    doc = {"name": "old", "criteria": [
        {"id": "a", "name": "A", "type": "technical", "metric_key": "sharpness",
         "weight": 0.5, "direction": "higher", "threshold": 0,
         "created_at": "2026-01-01T00:00:00Z", "updated_at": "2026-01-01T00:00:00Z"}
    ]}
    migrated = migrate_document(doc)
    assert migrated["schema_version"] == 1
    assert migrated["criteria"][0]["threshold_mode"] == "penalty"


def test_newer_schema_rejected():
    with pytest.raises(ValueError):
        migrate_document({"schema_version": 999, "name": "n", "criteria": []})


# --- import / export --------------------------------------------------------
def test_export_import_roundtrip_regenerates_ids():
    cset = default_criteria_set()
    doc = export_set(cset)
    imported = import_document(doc, regenerate_ids=True)
    assert imported.name == cset.name
    assert len(imported.criteria) == len(cset.criteria)
    # ids regenerated
    orig_ids = {c.id for c in cset.criteria}
    new_ids = {c.id for c in imported.criteria}
    assert orig_ids.isdisjoint(new_ids)


# --- repository CRUD --------------------------------------------------------
def test_seed_if_empty_creates_active_default(db):
    repo = CriteriaRepository(db)
    repo.seed_if_empty()
    sid, cset = repo.get_active()
    assert cset.name == "Default"
    assert len(repo.list_sets()) == 1


def test_seed_is_idempotent(db):
    repo = CriteriaRepository(db)
    repo.seed_if_empty()
    repo.seed_if_empty()
    assert len(repo.list_sets()) == 1


def test_create_activate_update_delete(db):
    repo = CriteriaRepository(db)
    repo.seed_if_empty()
    new = CriteriaSet(name="Portraits", criteria=default_criteria_set().criteria)
    sid = repo.create_set(new, active=False)
    assert len(repo.list_sets()) == 2

    repo.set_active(sid)
    active_id, _ = repo.get_active()
    assert active_id == sid

    got = repo.get_set(sid)[1]
    got.criteria[0].weight = 0.9
    repo.update_set(sid, got)
    assert repo.get_set(sid)[1].criteria[0].weight == 0.9

    repo.delete_set(sid)
    assert len(repo.list_sets()) == 1
