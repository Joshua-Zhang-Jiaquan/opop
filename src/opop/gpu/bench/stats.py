from __future__ import annotations

import math
import random
from dataclasses import dataclass
from statistics import fmean
from typing import Final

from opop.gpu.contracts import TimingPair

from .errors import InvalidObservationError

REPLICATE_COUNT: Final = 10_000
LCB_INDEX: Final = 499
PAIRS_PER_CASE: Final = 50
BOOTSTRAP_REPLICATES: Final = REPLICATE_COUNT
LOWER_BOUND_INDEX: Final = LCB_INDEX


@dataclass(frozen=True, slots=True)
class BootstrapSummary:
    point_estimate: float
    lower_confidence_bound: float
    replicates: tuple[float, ...]


def log_ratio(pair: TimingPair) -> float:
    return math.log(pair.baseline_ns) - math.log(pair.candidate_ns)


def case_mu(pairs: tuple[TimingPair, ...]) -> float:
    if not pairs:
        raise InvalidObservationError("pairs", "must not be empty")
    return fmean(log_ratio(pair) for pair in pairs)


def aggregate_ratio(case_means: tuple[float, ...]) -> float:
    if not case_means:
        raise InvalidObservationError("case_means", "must not be empty")
    return math.exp(fmean(case_means))


def replicate_aggregates(cases: tuple[tuple[TimingPair, ...], ...], seed: int) -> tuple[float, ...]:
    if not cases or any(len(pairs) != PAIRS_PER_CASE for pairs in cases):
        raise InvalidObservationError("cases", "each bootstrap case must contain exactly 50 pairs")
    if seed < 0:
        raise InvalidObservationError("seed", "must be nonnegative")
    generator = random.Random(seed)
    aggregates: list[float] = []
    for _ in range(REPLICATE_COUNT):
        means = tuple(
            fmean(log_ratio(pairs[generator.randrange(PAIRS_PER_CASE)]) for _ in range(PAIRS_PER_CASE))
            for pairs in cases
        )
        aggregates.append(aggregate_ratio(means))
    aggregates.sort()
    return tuple(aggregates)


def bootstrap_summary(cases: tuple[tuple[TimingPair, ...], ...], seed: int) -> BootstrapSummary:
    replicates = replicate_aggregates(cases, seed)
    point_estimate = aggregate_ratio(tuple(case_mu(pairs) for pairs in cases))
    return BootstrapSummary(point_estimate, replicates[LCB_INDEX], replicates)


pair_log_ratio = log_ratio
case_mean_log_ratio = case_mu
bootstrap_ratios = replicate_aggregates
