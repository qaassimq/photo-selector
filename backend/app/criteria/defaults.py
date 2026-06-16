"""First-run seeded "Default" criteria set (plan §5.3).

Reconciliation note: the plan's §5.3 JSON lists exposure with direction "higher",
but §6.3 specifies the exposure metric raw value as a *deviation penalty*
(lower-is-better, inverted at normalization). We implement the principled,
self-consistent design: the exposure raw value IS a deviation penalty, so its
seed `direction` is "lower". Sharpness and contrast remain higher-is-better.
"""
from __future__ import annotations

from .schema import CriteriaSet, Criterion

_SEED_TS = "2026-06-16T00:00:00Z"


def default_criteria_set() -> CriteriaSet:
    return CriteriaSet(
        schema_version=1,
        name="Default",
        criteria=[
            Criterion(
                id="c-cry", name="People crying", type="semantic",
                enabled=True, weight=0.30, direction="higher",
                threshold=40, threshold_mode="penalty",
                prompt_pos="people crying",
                prompt_neg="people crying tears of joy, happy, laughing",
                created_at=_SEED_TS, updated_at=_SEED_TS,
            ),
            Criterion(
                id="c-sad", name="Showing sadness", type="semantic",
                enabled=True, weight=0.20, direction="higher",
                threshold=35, threshold_mode="penalty",
                prompt_pos="people showing sadness",
                prompt_neg="people smiling and happy",
                created_at=_SEED_TS, updated_at=_SEED_TS,
            ),
            Criterion(
                id="c-sharp", name="Sharpness", type="technical",
                metric_key="sharpness", params={},
                enabled=True, weight=0.25, direction="higher",
                threshold=35, threshold_mode="gate",
                created_at=_SEED_TS, updated_at=_SEED_TS,
            ),
            Criterion(
                id="c-exp", name="Exposure", type="technical",
                metric_key="exposure",
                params={"mid_target": 128, "clip_high": 250, "clip_low": 5},
                enabled=True, weight=0.15, direction="lower",
                threshold=20, threshold_mode="penalty",
                created_at=_SEED_TS, updated_at=_SEED_TS,
            ),
            Criterion(
                id="c-con", name="Contrast", type="technical",
                metric_key="contrast", params={},
                enabled=True, weight=0.10, direction="higher",
                threshold=0, threshold_mode="penalty",
                created_at=_SEED_TS, updated_at=_SEED_TS,
            ),
        ],
    )
