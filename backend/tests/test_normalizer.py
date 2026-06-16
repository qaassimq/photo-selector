"""Unit tests for normalization to 0-100 and direction inversion (plan §6.4, §11.5)."""
import pytest

from app.criteria.schema import Criterion
from app.scoring.normalizer import fit_percentiles, normalize


def _tech(direction="higher", metric="sharpness"):
    return Criterion(id="t", name="T", type="technical", metric_key=metric, weight=0.5, direction=direction)


def _sem(neg=None, direction="higher"):
    return Criterion(id="s", name="S", type="semantic", prompt_pos="x", prompt_neg=neg, weight=0.5, direction=direction)


def test_technical_percentile_normalization_endpoints():
    raws = list(range(0, 101, 10))  # 0..100
    ctx = {"t": fit_percentiles(raws)}
    c = _tech("higher")
    p5, p95 = ctx["t"]
    assert normalize(p5, c, ctx) == pytest.approx(0.0, abs=0.5)
    assert normalize(p95, c, ctx) == pytest.approx(100.0, abs=0.5)
    # midpoint maps near 50
    assert normalize(50, c, ctx) == pytest.approx(50.0, abs=2.0)


def test_direction_lower_inverts():
    raws = list(range(0, 101, 10))
    ctx = {"t": fit_percentiles(raws)}
    hi = normalize(90, _tech("higher"), ctx)
    lo = normalize(90, _tech("lower"), ctx)
    assert lo == pytest.approx(100.0 - hi, abs=0.01)


def test_clipping_outside_percentile_window():
    raws = [10, 20, 30, 40, 50]
    ctx = {"t": fit_percentiles(raws)}
    c = _tech("higher")
    assert normalize(-100, c, ctx) == 0.0
    assert normalize(9999, c, ctx) == 100.0


def test_semantic_positive_only_calibration():
    c = _sem()
    # cos 0.15 -> 0, 0.40 -> 100, 0.275 -> ~46
    assert normalize(0.15, c, {}) == pytest.approx(0.0, abs=0.5)
    assert normalize(0.40, c, {}) == pytest.approx(100.0, abs=0.5)
    assert normalize(0.275, c, {}) == pytest.approx(50.0, abs=1.0)


def test_semantic_negative_pair_calibration():
    c = _sem(neg="contrasting")
    # margin window [-0.1, 0.2]
    assert normalize(-0.1, c, {}) == pytest.approx(0.0, abs=0.5)
    assert normalize(0.2, c, {}) == pytest.approx(100.0, abs=0.5)
