from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence, Tuple

from .. import fdi

@dataclass(frozen=True)
class LevelSpec:
    """One classification level."""

    name: str
    num_classes: int
    gt_field: str
    """Field name on the ``Instances`` object produced by the dataset mapper."""
    target_key: str
    """Key under which the criterion finds this level's labels in a target dict."""
    class_names: Tuple[str, ...]

    @property
    def logits_key(self) -> str:
        """Key this level's logits use inside the decoder's output dict."""
        return f"pred_logits_{self.name}"

    @property
    def loss_key(self) -> str:
        return f"loss_{self.name}"

    @property
    def pred_field(self) -> str:
        """Field name on the predicted ``Instances``."""
        return f"pred_{self.name}"

    @property
    def score_field(self) -> str:
        return f"pred_{self.name}_score"

LEVELS: Dict[str, LevelSpec] = {
    spec.name: spec
    for spec in (
        LevelSpec(
            "quadrant",
            fdi.NUM_QUADRANTS,
            "gt_quadrants",
            "quadrants",
            fdi.QUADRANT_NAMES,
        ),
        LevelSpec(
            "position",
            fdi.NUM_POSITIONS,
            "gt_positions",
            "positions",
            fdi.POSITION_NAMES,
        ),
        LevelSpec(
            "tooth",
            fdi.NUM_TEETH,
            "gt_teeth",
            "teeth",
            fdi.TOOTH_CLASS_NAMES,
        ),
        LevelSpec(
            "disease",
            fdi.NUM_DISEASES,
            "gt_diseases",
            "diseases",
            fdi.DISEASE_CLASS_NAMES,
        ),
    )
}

TASK_PRIMARY_LEVEL: Dict[str, str] = {
    "quadrant": "quadrant",
    "tooth": "tooth",
    "disease": "disease",
}

def get_level(name: str):
    try: 
        return LEVELS[name]
    except KeyError:
        raise ValueError(f"Unknown level {name!r}, must be one of {list(LEVELS)}")

def resolve_levels(names: Sequence[str]):
    seen = []
    for name in names:
        level = get_level(name)
        if level not in seen:
            seen.append(level)
    return tuple(seen)

__all__ = ["LevelSpec", "LEVELS", "TASK_PRIMARY_LEVEL", "get_level", "resolve_levels"]