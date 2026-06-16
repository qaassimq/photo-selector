"""Unit tests for weighted combination, gate/penalty, and tie-breaks (plan §6.5-§6.7)."""
import pytest

from app.config import settings
from app.criteria.schema import Criterion
from app.scoring.ranker import ScoreCell, ScoredImage, combine, rank


def _crit(cid, weight, threshold=0, mode="penalty", ctype="technical", metric="contrast"):
    kw = dict(id=cid, name=cid, type=ctype, weight=weight, threshold=threshold,
              threshold_mode=mode, direction="higher")
    if ctype == "technical":
        kw["metric_key"] = metric
    else:
        kw["prompt_pos"] = "x"
    return Criterion(**kw)


def test_weight_normalization_across_enabled():
    crits = [_crit("a", 0.3), _crit("b", 0.1)]
    cells = {"a": ScoreCell("a", 0, 80), "b": ScoreCell("b", 0, 40)}
    overall, gated = combine(cells, crits)
    # normalized weights 0.75 / 0.25
    assert overall == pytest.approx(0.75 * 80 + 0.25 * 40, abs=1e-6)
    assert cells["a"].weight_norm == pytest.approx(0.75)
    assert not gated


def test_gate_flags_but_keeps_subscore_for_display():
    crits = [_crit("a", 1.0, threshold=50, mode="gate", metric="sharpness")]
    cells = {"a": ScoreCell("a", 0, 30)}  # 30 < 50 -> gate trips
    overall, gated = combine(cells, crits)
    assert gated is True
    assert cells["a"].triggered is True
    assert cells["a"].effective_sub == 30  # unchanged for gate
    assert overall == pytest.approx(30)    # display overall from unmodified sub


def test_penalty_halves_subscore_and_feeds_overall():
    crits = [_crit("a", 1.0, threshold=60, mode="penalty")]
    cells = {"a": ScoreCell("a", 0, 50)}  # 50 < 60 -> penalty
    overall, gated = combine(cells, crits)
    assert gated is False
    assert cells["a"].effective_sub == pytest.approx(50 * settings.penalty_factor)
    assert overall == pytest.approx(25.0)


def test_threshold_zero_is_off():
    crits = [_crit("a", 1.0, threshold=0, mode="gate")]
    cells = {"a": ScoreCell("a", 0, 0.0)}
    overall, gated = combine(cells, crits)
    assert gated is False
    assert cells["a"].triggered is False


def test_rank_excludes_gated_and_assigns_ranks():
    crits = [_crit("a", 1.0, metric="sharpness")]
    imgs = [
        ScoredImage(1, "a.jpg", overall=80, breakdown={"a": ScoreCell("a", 0, 80, 80)}),
        ScoredImage(2, "b.jpg", overall=60, breakdown={"a": ScoreCell("a", 0, 60, 60)}),
        ScoredImage(3, "c.jpg", overall=90, gated=True, breakdown={"a": ScoreCell("a", 0, 90, 90)}),
    ]
    shortlist = rank(imgs, crits)
    assert [s.image_id for s in shortlist] == [1, 2]
    assert imgs[2].shortlisted is False and imgs[2].rank is None


def test_tiebreak_by_sharpness_then_filename():
    crits = [_crit("sh", 0.5, metric="sharpness"), _crit("co", 0.5, metric="contrast")]
    # equal overall, different sharpness sub
    a = ScoredImage(1, "z.jpg", overall=70,
                    breakdown={"sh": ScoreCell("sh", 0, 60, 60), "co": ScoreCell("co", 0, 80, 80)})
    b = ScoredImage(2, "a.jpg", overall=70,
                    breakdown={"sh": ScoreCell("sh", 0, 90, 90), "co": ScoreCell("co", 0, 50, 50)})
    shortlist = rank([a, b], crits)
    assert [s.image_id for s in shortlist] == [2, 1]  # b wins on higher sharpness sub
