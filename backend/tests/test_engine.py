"""Integration tests for the scoring engine over synthetic artifacts (plan §6.6)."""
import cv2
import numpy as np

from app.criteria.schema import Criterion
from app.scoring.cv_scorers import compute_cv_metrics
from app.scoring.engine import ImageArtifact, score_images


def _checker(blur=0):
    img = np.zeros((256, 256, 3), np.uint8)
    img[::16] = 255
    img[:, ::16] = 255
    if blur:
        img = cv2.GaussianBlur(img, (21, 21), blur)
    return img


def _art(i, img):
    return ImageArtifact(i, f"{i:02d}.jpg", compute_cv_metrics(img), None, None)


def _sharp_crit(threshold=0, mode="penalty"):
    return Criterion(id="sh", name="Sharpness", type="technical", metric_key="sharpness",
                     weight=1.0, threshold=threshold, threshold_mode=mode, direction="higher")


def test_sharp_outranks_blurry():
    arts = [_art(1, _checker(0)), _art(2, _checker(8)), _art(3, _checker(4))]
    res = score_images(arts, [_sharp_crit()])
    assert res.shortlist[0].image_id == 1          # crisp checker ranks first
    # the crisp image must outrank both blurred ones
    sharp_overall = next(s.overall for s in res.all if s.image_id == 1)
    assert all(sharp_overall >= s.overall for s in res.all)


def test_gate_excludes_blurriest():
    arts = [_art(1, _checker(0)), _art(2, _checker(8)), _art(3, _checker(4))]
    res = score_images(arts, [_sharp_crit(threshold=50, mode="gate")])
    gated_ids = {s.image_id for s in res.all if s.gated}
    assert 2 in gated_ids                          # blurriest gated out
    assert 2 not in {s.image_id for s in res.shortlist}


def _cv(sharp, con):
    # Minimal cv dict; sharpness/contrast scorers read only these keys.
    return {"sharpness": float(sharp), "contrast": float(con)}


def test_weight_edit_changes_overall_but_not_subscores():
    # Three images whose sharpness vs contrast orderings differ, so an image can
    # be sharpness-strong / contrast-weak — its overall then depends on weights.
    arts = [
        ImageArtifact(1, "01.jpg", _cv(100, 10), None, None),
        ImageArtifact(2, "02.jpg", _cv(50, 50), None, None),
        ImageArtifact(3, "03.jpg", _cv(10, 100), None, None),
    ]
    sh = Criterion(id="sh", name="Sharpness", type="technical", metric_key="sharpness", weight=0.5, direction="higher")
    co = Criterion(id="co", name="Contrast", type="technical", metric_key="contrast", weight=0.5, direction="higher")
    res_a = score_images(arts, [sh, co])
    res_b = score_images(arts, [sh.model_copy(update={"weight": 0.9}), co.model_copy(update={"weight": 0.1})])
    a0 = next(s for s in res_a.all if s.image_id == 1)
    b0 = next(s for s in res_b.all if s.image_id == 1)
    # sub-scores (pre-weight) identical; overall differs because weights changed
    assert a0.breakdown["sh"].sub == b0.breakdown["sh"].sub
    assert a0.overall != b0.overall


def test_deterministic_across_runs():
    arts1 = [_art(1, _checker(0)), _art(2, _checker(8)), _art(3, _checker(4))]
    arts2 = [_art(1, _checker(0)), _art(2, _checker(8)), _art(3, _checker(4))]
    r1 = score_images(arts1, [_sharp_crit()])
    r2 = score_images(arts2, [_sharp_crit()])
    assert [s.image_id for s in r1.shortlist] == [s.image_id for s in r2.shortlist]
    assert [round(s.overall, 6) for s in r1.shortlist] == [round(s.overall, 6) for s in r2.shortlist]


def test_disabled_criteria_excluded_from_weighting():
    arts = [_art(1, _checker(0)), _art(2, _checker(8))]
    on = Criterion(id="sh", name="Sharpness", type="technical", metric_key="sharpness", weight=0.5, direction="higher")
    off = Criterion(id="co", name="Contrast", type="technical", metric_key="contrast",
                    weight=0.5, direction="higher", enabled=False)
    res = score_images(arts, [on, off])
    # only the enabled criterion appears in the breakdown
    assert set(res.all[0].breakdown.keys()) == {"sh"}
