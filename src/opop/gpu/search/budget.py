from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import assert_never

from .domain import Counters, Fidelity, GpuSearchError, SearchBudget, StopReason
from .identity import SearchCacheIdentity


@dataclass(frozen=True, slots=True)
class StageCostEstimate:
    expected_gpu_seconds: float
    maximum_gpu_seconds: float

    def __post_init__(self) -> None:
        values = (self.expected_gpu_seconds, self.maximum_gpu_seconds)
        if not all(math.isfinite(value) and value >= 0 for value in values):
            raise GpuSearchError("stage costs must be finite and nonnegative")
        if self.maximum_gpu_seconds < self.expected_gpu_seconds:
            raise GpuSearchError("stage maximum cost must cover expected cost")


@dataclass(frozen=True, slots=True)
class BudgetState:
    counters: Counters = Counters()
    reserved_gpu_seconds: float = 0.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.reserved_gpu_seconds) or self.reserved_gpu_seconds < 0:
            raise GpuSearchError("reserved GPU seconds must be finite and nonnegative")

    def remaining_gpu_seconds(self, budget: SearchBudget) -> float:
        return budget.gpu_seconds - self.counters.gpu_seconds - self.reserved_gpu_seconds


@dataclass(frozen=True, slots=True)
class StageReservation:
    identity: SearchCacheIdentity
    estimate: StageCostEstimate

    @property
    def stage(self) -> Fidelity:
        return self.identity.fidelity


@dataclass(frozen=True, slots=True)
class StopEvidence:
    reason: StopReason
    stage: Fidelity
    state: BudgetState


def admit_proposal(state: BudgetState, budget: SearchBudget) -> BudgetState | StopEvidence:
    """Atomically consume one proposal token or return its refusal evidence."""
    if state.counters.proposals >= budget.proposals:
        return StopEvidence(StopReason.PROPOSAL_CAP, Fidelity.STATIC, state)
    return BudgetState(replace(state.counters, proposals=state.counters.proposals + 1), state.reserved_gpu_seconds)


def admit_stage(state: BudgetState, budget: SearchBudget, identity: SearchCacheIdentity) -> BudgetState | StopEvidence:
    """Atomically consume the selected non-proposal stage token."""
    match identity.fidelity:
        case Fidelity.STATIC:
            return state
        case Fidelity.COMPILE:
            return _admit_counter(state, budget, "compiles", StopReason.COMPILE_CAP, identity.fidelity)
        case Fidelity.MICRO:
            return _admit_counter(state, budget, "micro", StopReason.MICRO_CAP, identity.fidelity)
        case Fidelity.REPRESENTATIVE:
            return _admit_counter(state, budget, "representative", StopReason.REPRESENTATIVE_CAP, identity.fidelity)
        case Fidelity.FULL_TUNING:
            return _admit_counter(state, budget, "full_evaluations", StopReason.FULL_CAP, identity.fidelity)
        case unreachable:
            assert_never(unreachable)


def reserve(
    state: BudgetState, budget: SearchBudget, identity: SearchCacheIdentity, estimate: StageCostEstimate
) -> tuple[BudgetState, StageReservation] | StopEvidence:
    """Acquire an exact stage token and its maximum GPU-time reservation."""
    admitted = admit_stage(state, budget, identity)
    if isinstance(admitted, StopEvidence):
        return admitted
    if estimate.maximum_gpu_seconds > admitted.remaining_gpu_seconds(budget):
        return StopEvidence(StopReason.GPU_SECONDS_CAP, identity.fidelity, state)
    return BudgetState(admitted.counters, admitted.reserved_gpu_seconds + estimate.maximum_gpu_seconds), StageReservation(identity, estimate)


def reconcile(state: BudgetState, reservation: StageReservation, actual_gpu_seconds: float) -> BudgetState:
    """Replace a live maximum reservation with its actual GPU-time charge."""
    if not math.isfinite(actual_gpu_seconds) or actual_gpu_seconds < 0:
        raise GpuSearchError("actual GPU seconds must be finite and nonnegative")
    if actual_gpu_seconds > reservation.estimate.maximum_gpu_seconds:
        raise GpuSearchError("actual GPU seconds exceed stage reservation")
    if state.reserved_gpu_seconds < reservation.estimate.maximum_gpu_seconds:
        raise GpuSearchError("stage reservation is not live")
    counters = replace(state.counters, gpu_seconds=state.counters.gpu_seconds + actual_gpu_seconds)
    return BudgetState(counters, state.reserved_gpu_seconds - reservation.estimate.maximum_gpu_seconds)


def release(state: BudgetState, reservation: StageReservation) -> BudgetState:
    """Release a live reservation when no GPU time was consumed."""
    if state.reserved_gpu_seconds < reservation.estimate.maximum_gpu_seconds:
        raise GpuSearchError("stage reservation is not live")
    return BudgetState(state.counters, state.reserved_gpu_seconds - reservation.estimate.maximum_gpu_seconds)


def _admit_counter(
    state: BudgetState, budget: SearchBudget, field: str, reason: StopReason, stage: Fidelity
) -> BudgetState | StopEvidence:
    current = getattr(state.counters, field)
    if current >= getattr(budget, field):
        return StopEvidence(reason, stage, state)
    return BudgetState(replace(state.counters, **{field: current + 1}), state.reserved_gpu_seconds)


__all__ = (
    "BudgetState", "StageCostEstimate", "StageReservation", "StopEvidence", "admit_proposal",
    "admit_stage", "reconcile", "release", "reserve",
)
