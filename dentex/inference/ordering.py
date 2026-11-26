"""Order-aware decoding: number the teeth jointly instead of one by one.

The greedy decoder keeps, for each FDI number, the single best-scoring
detection.  That treats enumeration as 32 independent decisions, and it fails
in a characteristic way: when the model calls two neighbouring teeth "41", the
weaker one is thrown away -- a tooth that was *found* disappears because it was
*mislabelled*.

But the labels are not independent.  Along each arch the teeth appear on a
panoramic x-ray in a fixed left-to-right order: 18 ... 11, 21 ... 28 on top and
48 ... 41, 31 ... 38 below.  So the assignment can be solved jointly:

    pick, for the detections of one jaw sorted by x, a strictly increasing
    sequence of arch slots that maximises the summed log-probability.

That is a monotone alignment, solved exactly by a small dynamic programme
(n detections x 16 slots).  In the example above the second "41" is moved to
the best free neighbouring slot -- 42 or 31, whichever its own distribution and
its position support -- instead of being dropped.

It needs no training and runs on any checkpoint, which makes it a free extra
column in the ablation table.

Two assumptions are worth knowing about:

* **Jaw membership comes from the model**: a detection belongs to the arch that
  holds more of its probability mass.  Upper/lower confusions were absent from
  the observed errors, so this is the stable part of the prediction.
* **x-order equals arch order.**  True for erupted teeth; an impacted third
  molar lying over the second molar's roots can violate it.  Such a tooth is
  then relabelled or dropped -- see ``drop_penalty``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .. import fdi
from .pipeline import RawInstances, _nms


@dataclass
class Candidate:
    """One physical detection with its whole class distribution."""

    box: np.ndarray       # [4] xyxy
    scores: np.ndarray    # [C] detection score per class
    row: int              # representative row in the source RawInstances

    @property
    def best(self) -> float:
        return float(self.scores.max())

    @property
    def x_center(self) -> float:
        return float(self.box[0] + self.box[2]) / 2.0


def group_candidates(
    raw: RawInstances,
    num_classes: int = fdi.NUM_TEETH,
    floor: float = 1e-4,
) -> List[Candidate]:
    """Regroup (query, class) rows into one candidate per physical detection.

    Mask2Former's top-k returns the same query several times with different
    labels.  Rows are grouped by query index when the model emitted it, and by
    identical box otherwise (rows of one query share their box exactly).

    When the full class distribution is available each candidate gets real
    scores for all classes; otherwise only the classes that survived the top-k
    are known and the rest sit at ``floor``.
    """
    if len(raw) == 0:
        return []

    if raw.queries is not None:
        keys = [int(q) for q in raw.queries]
    else:
        keys = [np.round(box, 2).tobytes() for box in raw.boxes]

    groups: Dict[object, List[int]] = {}
    for row, key in enumerate(keys):
        groups.setdefault(key, []).append(row)

    candidates: List[Candidate] = []
    for rows in groups.values():
        representative = max(rows, key=lambda r: float(raw.scores[r]))
        if raw.class_probs is not None:
            probs = np.asarray(raw.class_probs[representative], dtype=np.float64)
            if raw.mask_scores is not None:
                mask_score = float(raw.mask_scores[representative])
            else:
                own = float(probs[int(raw.classes[representative])])
                mask_score = float(raw.scores[representative]) / max(own, 1e-12)
            scores = probs * mask_score
        else:
            scores = np.full(num_classes, floor, dtype=np.float64)
            for row in rows:
                label = int(raw.classes[row])
                scores[label] = max(scores[label], float(raw.scores[row]))
        candidates.append(
            Candidate(box=np.asarray(raw.boxes[representative]), scores=scores, row=representative)
        )
    return candidates


def _align(
    candidates: Sequence[Candidate],
    arch: Sequence[int],
    floor: float,
    drop_penalty: float,
) -> List[Optional[int]]:
    """Monotone alignment of x-sorted candidates to arch slots.

    Returns, per candidate, the assigned tooth class id or ``None`` if dropping
    it scores better than any consistent label.
    """
    n, m = len(candidates), len(arch)
    if n == 0:
        return []

    value = np.empty((n, m), dtype=np.float64)
    drop = np.empty(n, dtype=np.float64)
    for i, candidate in enumerate(candidates):
        value[i] = np.log(np.maximum(candidate.scores[list(arch)], floor))
        # Dropping a confident detection is expensive, a weak one cheap.
        drop[i] = drop_penalty * np.log(max(1.0 - candidate.best, floor))

    best = np.full((n + 1, m + 1), -np.inf)
    best[0, :] = 0.0
    for i in range(1, n + 1):
        best[i, 0] = best[i - 1, 0] + drop[i - 1]
        for j in range(1, m + 1):
            best[i, j] = max(
                best[i, j - 1],                                # slot j-1 stays empty
                best[i - 1, j - 1] + value[i - 1, j - 1],      # candidate i-1 takes slot j-1
                best[i - 1, j] + drop[i - 1],                  # candidate i-1 is dropped
            )

    assigned: List[Optional[int]] = [None] * n
    i, j = n, m
    while i > 0:
        if j > 0 and best[i, j] == best[i - 1, j - 1] + value[i - 1, j - 1]:
            assigned[i - 1] = int(arch[j - 1])
            i, j = i - 1, j - 1
        elif j > 0 and best[i, j] == best[i, j - 1]:
            j -= 1
        else:
            i -= 1
    return assigned


def order_aware_decode(
    raw: RawInstances,
    score_threshold: float = 0.5,
    nms_threshold: float = 0.6,
    floor: float = 1e-4,
    drop_penalty: float = 2.0,
) -> RawInstances:
    """Decode tooth detections with the arch-order constraint.

    Args:
        raw: output of the tooth model (primary classes are the 32 teeth).
        score_threshold: a detection is kept if its best class score reaches
            this -- the same meaning the threshold has for the greedy decoder.
        nms_threshold: box IoU above which two detections are the same tooth.
        floor: probability assigned to a label the model gave no support to.
        drop_penalty: multiplies the log-cost of discarding a detection.
            Higher values relabel more and drop less.  It is a hyper-parameter:
            tune it on the validation split, not on the hold-out.

    Returns:
        A :class:`RawInstances` with one row per kept tooth, ``classes`` holding
        the jointly assigned tooth ids, ordered by descending score.
    """
    candidates = [c for c in group_candidates(raw, floor=floor) if c.best >= score_threshold]
    if not candidates:
        return raw.select(np.zeros(0, dtype=int))

    boxes = np.stack([c.box for c in candidates])
    best = np.asarray([c.best for c in candidates])
    candidates = [candidates[i] for i in _nms(boxes, best, nms_threshold)]

    upper_ids, lower_ids = list(fdi.ARCH_UPPER), list(fdi.ARCH_LOWER)
    jaws: Tuple[List[Candidate], List[Candidate]] = ([], [])
    for candidate in candidates:
        upper_mass = float(candidate.scores[upper_ids].sum())
        lower_mass = float(candidate.scores[lower_ids].sum())
        jaws[0 if upper_mass >= lower_mass else 1].append(candidate)

    rows: List[int] = []
    labels: List[int] = []
    scores: List[float] = []
    for jaw, members in enumerate(jaws):
        members.sort(key=lambda c: c.x_center)
        for candidate, label in zip(members, _align(members, fdi.ARCHES[jaw], floor, drop_penalty)):
            if label is None:
                continue
            rows.append(candidate.row)
            labels.append(label)
            scores.append(candidate.best)

    if not rows:
        return raw.select(np.zeros(0, dtype=int))

    order = np.argsort(-np.asarray(scores))
    decoded = raw.select(np.asarray(rows, dtype=int)[order])
    decoded.classes = np.asarray(labels, dtype=np.int64)[order]
    decoded.scores = np.asarray(scores, dtype=np.float32)[order]
    return decoded


__all__ = ["Candidate", "group_candidates", "order_aware_decode"]
