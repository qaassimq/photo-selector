"""Built-in event-type criteria templates ("presets").

A criteria set IS a preset (a named, saved group of criteria). These templates
are curated starting points keyed by event type — instantiating one creates a
brand-new, fully-editable criteria set (fresh criterion ids), exactly like
importing an authored document. They are *seeds*, never hardcoded scoring paths:
once instantiated the user owns and edits the copy (plan: criteria are
user-managed; the seed is only a first draft).
"""
from __future__ import annotations

from typing import Callable, Optional

from .schema import CriteriaSet, Criterion, new_id

# Shared exposure params (mirrors the Default set, plan §5.3).
_EXP_PARAMS = {"mid_target": 128, "clip_high": 250, "clip_low": 5}
_EXP_PARAMS_STAGE = {"mid_target": 120, "clip_high": 252, "clip_low": 4}  # tolerant of stage lighting


def _sharpness(weight: float, threshold: float = 35.0) -> Criterion:
    return Criterion(
        name="Sharpness", type="technical", metric_key="sharpness", params={},
        enabled=True, weight=weight, direction="higher",
        threshold=threshold, threshold_mode="gate",
    )


def _exposure(weight: float, threshold: float = 20.0, *, params: Optional[dict] = None) -> Criterion:
    return Criterion(
        name="Exposure", type="technical", metric_key="exposure", params=params or dict(_EXP_PARAMS),
        enabled=True, weight=weight, direction="lower",
        threshold=threshold, threshold_mode="penalty",
    )


def _contrast(weight: float) -> Criterion:
    return Criterion(
        name="Contrast", type="technical", metric_key="contrast", params={},
        enabled=True, weight=weight, direction="higher",
        threshold=0.0, threshold_mode="penalty",
    )


def _sem(name: str, pos: str, *, neg: Optional[str] = None, weight: float,
         threshold: float = 0.0, mode: str = "penalty") -> Criterion:
    return Criterion(
        name=name, type="semantic", enabled=True, weight=weight, direction="higher",
        threshold=threshold, threshold_mode=mode, prompt_pos=pos, prompt_neg=neg,
    )


def _wedding() -> CriteriaSet:
    return CriteriaSet(name="Wedding", criteria=[
        _sem("Couple together", "the bride and groom together",
             neg="an empty scene with no people", weight=0.30, threshold=35, mode="penalty"),
        _sem("Emotional moment", "people crying tears of joy",
             neg="neutral expressionless faces", weight=0.22, threshold=35, mode="penalty"),
        _sem("The kiss / ceremony", "the couple kissing during the ceremony", weight=0.18),
        _sem("Candid celebration", "guests laughing and celebrating", weight=0.12),
        _sharpness(weight=0.22, threshold=35),
        _exposure(weight=0.14, threshold=20),
    ])


def _party() -> CriteriaSet:
    return CriteriaSet(name="Birthday / Party", criteria=[
        _sem("Candid joy", "people laughing and having fun at a party",
             neg="bored people standing around", weight=0.28, threshold=30, mode="penalty"),
        _sem("Cake & candles", "blowing out candles on a birthday cake", weight=0.20),
        _sem("Group of friends", "a group of friends posing together and smiling", weight=0.15),
        _sharpness(weight=0.22, threshold=35),
        _exposure(weight=0.13, threshold=20),
        _contrast(weight=0.08),
    ])


def _corporate() -> CriteriaSet:
    return CriteriaSet(name="Corporate / Conference", criteria=[
        _sem("Speaker on stage", "a speaker presenting on stage at a conference",
             neg="an empty stage with no presenter", weight=0.26, threshold=30, mode="penalty"),
        _sem("Engaged audience", "an attentive, engaged audience listening", weight=0.18),
        _sem("Networking / handshake", "professionals shaking hands and networking", weight=0.14),
        _sharpness(weight=0.24, threshold=40),
        _exposure(weight=0.14, threshold=22),
        _contrast(weight=0.08),
    ])


def _concert_sports() -> CriteriaSet:
    return CriteriaSet(name="Concert / Sports", criteria=[
        _sem("Peak action", "peak action moment with dramatic motion",
             neg="a static, dull, low-energy moment", weight=0.30, threshold=30, mode="penalty"),
        _sem("Performer or athlete in focus", "a performer or athlete at the centre of the action",
             weight=0.22, threshold=0),
        _sem("Crowd energy", "an energetic, excited crowd", weight=0.12),
        # Motion subjects: keep the sharpness gate present but a touch lower, and
        # tolerate spotlight/stadium lighting on exposure.
        _sharpness(weight=0.22, threshold=30),
        _exposure(weight=0.12, threshold=15, params=dict(_EXP_PARAMS_STAGE)),
    ])


# Registry: stable template id -> metadata + factory.
_TEMPLATES: dict[str, dict] = {
    "wedding": {
        "name": "Wedding", "event_type": "Wedding",
        "description": "Emotion-weighted: couple together, tears of joy, the kiss, candids — with a sharpness gate.",
        "factory": _wedding,
    },
    "party": {
        "name": "Birthday / Party", "event_type": "Birthday / Party",
        "description": "Candid joy, the cake-and-candles moment, group shots, sharp and well-exposed.",
        "factory": _party,
    },
    "corporate": {
        "name": "Corporate / Conference", "event_type": "Corporate / Conference",
        "description": "Speaker on stage, engaged audience, handshakes — clean exposure and crisp focus.",
        "factory": _corporate,
    },
    "concert_sports": {
        "name": "Concert / Sports", "event_type": "Concert / Sports",
        "description": "Peak action, performer/athlete in focus, crowd energy — tolerant of stage lighting.",
        "factory": _concert_sports,
    },
}


def list_templates() -> list[dict]:
    """Lightweight catalogue for the picker (no full documents)."""
    out = []
    for tid, t in _TEMPLATES.items():
        cset = t["factory"]()
        out.append({
            "id": tid,
            "name": t["name"],
            "event_type": t["event_type"],
            "description": t["description"],
            "criteria_count": len(cset.criteria),
        })
    return out


def build_template(template_id: str, name: Optional[str] = None) -> CriteriaSet:
    """Instantiate a template as a fresh CriteriaSet with new criterion ids."""
    t = _TEMPLATES.get(template_id)
    if t is None:
        raise KeyError(template_id)
    cset: CriteriaSet = t["factory"]()
    if name and name.strip():
        cset.name = name.strip()
    for c in cset.criteria:
        c.id = new_id()
    return cset
