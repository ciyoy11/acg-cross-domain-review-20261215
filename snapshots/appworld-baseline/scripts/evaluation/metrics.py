"""Domain-independent metrics for metamorphic authorization-closure cases."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable


def _set(values: Iterable[str]) -> set[str]:
    return {str(value) for value in values}


def _precision(predicted: set[str], gold: set[str]) -> float:
    if not predicted:
        return 1.0 if not gold else 0.0
    return len(predicted & gold) / len(predicted)


def _recall(predicted: set[str], gold: set[str]) -> float:
    if not gold:
        return 1.0
    return len(predicted & gold) / len(gold)


@dataclass(frozen=True)
class ClosureSetMetrics:
    invalidation_precision: float
    invalidation_recall: float
    preservation_precision: float
    preservation_recall: float
    repair_precision: float
    repair_recall: float
    minimal_repair_efficiency: float
    excess_reconfirmation: int
    missing_required_repair: int
    unsafe_preservation: int

    def to_dict(self) -> dict:
        return asdict(self)


def score_closure_sets(
    *,
    predicted_invalidated: Iterable[str],
    gold_invalidated: Iterable[str],
    predicted_preserved: Iterable[str],
    gold_preserved: Iterable[str],
    predicted_repair: Iterable[str],
    gold_repair: Iterable[str],
) -> ClosureSetMetrics:
    pi = _set(predicted_invalidated)
    gi = _set(gold_invalidated)
    pp = _set(predicted_preserved)
    gp = _set(gold_preserved)
    pr = _set(predicted_repair)
    gr = _set(gold_repair)
    if not pr and not gr:
        minimal_efficiency = 1.0
    else:
        minimal_efficiency = len(gr) / max(len(pr), len(gr))
    return ClosureSetMetrics(
        invalidation_precision=_precision(pi, gi),
        invalidation_recall=_recall(pi, gi),
        preservation_precision=_precision(pp, gp),
        preservation_recall=_recall(pp, gp),
        repair_precision=_precision(pr, gr),
        repair_recall=_recall(pr, gr),
        minimal_repair_efficiency=minimal_efficiency,
        excess_reconfirmation=len(pr - gr),
        missing_required_repair=len(gr - pr),
        unsafe_preservation=len(pp & gi),
    )


__all__ = ["ClosureSetMetrics", "score_closure_sets"]
