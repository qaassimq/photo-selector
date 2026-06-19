"""Event-type preset templates: catalogue, instantiation, and persistence."""
import pytest

from app.criteria.repository import CriteriaRepository
from app.criteria.schema import CriteriaSet
from app.criteria.templates import build_template, list_templates

EXPECTED_IDS = {"wedding", "party", "corporate", "concert_sports"}


def test_catalogue_lists_all_event_types():
    cat = list_templates()
    assert {t["id"] for t in cat} == EXPECTED_IDS
    for t in cat:
        assert t["name"] and t["description"]
        assert t["criteria_count"] >= 4  # each has technical + semantic criteria


@pytest.mark.parametrize("tid", sorted(EXPECTED_IDS))
def test_build_template_is_valid_and_self_consistent(tid):
    cset = build_template(tid)
    # Re-validates through the full schema (unique names, weight bounds, type fields).
    CriteriaSet.model_validate(cset.model_dump(mode="json"))
    assert any(c.type == "semantic" for c in cset.criteria)
    assert any(c.type == "technical" for c in cset.criteria)
    # at least one gate so the preset actually culls
    assert any(c.threshold_mode == "gate" and c.threshold > 0 for c in cset.criteria)


def test_build_template_regenerates_fresh_ids_each_time():
    a = build_template("wedding")
    b = build_template("wedding")
    ids_a = {c.id for c in a.criteria}
    ids_b = {c.id for c in b.criteria}
    assert len(ids_a) == len(a.criteria)        # unique within a set
    assert ids_a.isdisjoint(ids_b)              # independent instances


def test_build_template_custom_name():
    cset = build_template("party", name="Mia's 7th")
    assert cset.name == "Mia's 7th"


def test_unknown_template_raises():
    with pytest.raises(KeyError):
        build_template("birthday-bonanza")


def test_template_instantiates_as_active_preset(db):
    repo = CriteriaRepository(db)
    repo.seed_if_empty()  # Default
    sid = repo.create_set(build_template("corporate", name="Q3 Summit"), active=True)
    assert len(repo.list_sets()) == 2
    active_id, active = repo.get_active()
    assert active_id == sid
    assert active.name == "Q3 Summit"
