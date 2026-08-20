from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol, assert_never

from opop.gpu.artifacts import ArtifactId, ArtifactKind, ArtifactRecord, make_artifact, sha256_id

from .budget import StageCostEstimate, StageReservation
from .domain import (
    AttemptIdentity,
    AttemptOutcome,
    BackendId,
    CandidateParameters,
    EvaluationFailure,
    Fidelity,
    GpuSearchError,
    ModelMethodId,
    TimingAdmission,
    TimingAdmissionId,
    VerificationReportId,
)
from .identity import SearchCacheIdentity, candidate_id


@dataclass(frozen=True, slots=True)
class StageEvaluation:
    identity: SearchCacheIdentity
    outcome: AttemptOutcome
    score: float | None
    artifacts: tuple[ArtifactRecord, ...]
    failure_artifact_id: ArtifactId | None

    def __post_init__(self) -> None:
        if self.identity.fidelity is not self.outcome.stage or self.identity.candidate_id != candidate_id(self.outcome.candidate):
            raise GpuSearchError("stage evaluation identity does not match its outcome")
        if not self.artifacts:
            raise GpuSearchError("stage evaluation failure or artifacts are invalid")
        if self.failure_artifact_id is not None and self.failure_artifact_id not in {item.content_id for item in self.artifacts}:
            raise GpuSearchError("stage evaluation failure artifact is invalid")
        if (self.outcome.failure is None) != (self.failure_artifact_id is None):
            raise GpuSearchError("stage evaluation failure evidence is invalid")
        success = self.outcome.failure is None and self.identity.fidelity is Fidelity.FULL_TUNING
        if success and (self.score is None or not math.isfinite(self.score)):
            raise GpuSearchError("successful full evaluation requires a finite score")
        if not success and self.score is not None:
            raise GpuSearchError("scores are limited to successful full evaluations")

    @property
    def artifact_id(self) -> ArtifactId:
        return self.artifacts[-1].content_id

    @property
    def artifact_ids(self) -> tuple[ArtifactId, ...]:
        return tuple(item.content_id for item in self.artifacts)


class SearchEvaluator(Protocol):
    @property
    def backend(self) -> ArtifactId: ...

    @property
    def score_upper_bound(self) -> float | None: ...

    def estimate(self, identity: SearchCacheIdentity, candidate: CandidateParameters) -> StageCostEstimate: ...

    def evaluate(
        self, identity: SearchCacheIdentity, candidate: CandidateParameters, reservation: StageReservation
    ) -> StageEvaluation: ...


Score = Callable[[CandidateParameters], float]


class DeterministicSyntheticEvaluator(SearchEvaluator):
    """Deterministic test evaluator with intentional mutable invocation counters."""

    def __init__(
        self,
        score: Score | None = None,
        failure: EvaluationFailure | None = None,
        stage_costs: tuple[StageCostEstimate, ...] = (StageCostEstimate(1.0, 1.0),) * 5,
        stage_failures: tuple[EvaluationFailure | None, ...] = (None,) * 5,
        score_upper_bound: float | None = None,
        available_vram_bytes: int | None = None,
    ) -> None:
        if len(stage_costs) != len(Fidelity) or len(stage_failures) != len(Fidelity):
            raise GpuSearchError("synthetic evaluator requires one cost and failure per stage")
        if score_upper_bound is not None and not math.isfinite(score_upper_bound):
            raise GpuSearchError("synthetic evaluator score upper bound must be finite")
        if available_vram_bytes is not None and available_vram_bytes < 0:
            raise GpuSearchError("synthetic evaluator available VRAM must be nonnegative")
        self.score = score
        self.failure = failure
        self.stage_costs = stage_costs
        self.stage_failures = stage_failures
        self._score_upper_bound = score_upper_bound
        self._available_vram_bytes = available_vram_bytes
        self.call_count = 0

    @property
    def score_upper_bound(self) -> float | None:
        return self._score_upper_bound

    @property
    def backend(self) -> ArtifactId:
        return sha256_id(b"synthetic")

    @property
    def backend_id(self) -> str:
        return "synthetic"

    def estimate(self, identity: SearchCacheIdentity, candidate: CandidateParameters) -> StageCostEstimate:
        del candidate
        return self.stage_costs[tuple(Fidelity).index(identity.fidelity)]

    def evaluate(
        self,
        identity: SearchCacheIdentity,
        candidate: CandidateParameters,
        reservation: StageReservation,
    ) -> StageEvaluation:
        return self._evaluate_reserved(identity, candidate, reservation)

    def _evaluate_reserved(
        self, identity: SearchCacheIdentity, candidate: CandidateParameters, reservation: StageReservation
    ) -> StageEvaluation:
        if reservation.identity != identity or candidate_id(candidate) != identity.candidate_id:
            raise GpuSearchError("synthetic evaluation requires its exact reservation and candidate")
        self.call_count += 1
        failure = self._failure(identity.fidelity)
        if (
            failure is None
            and self._available_vram_bytes is not None
            and candidate.required_vram_bytes > self._available_vram_bytes
            and identity.fidelity is Fidelity.MICRO
        ):
            failure = EvaluationFailure.OOM
        report = VerificationReportId(f"report:{candidate.id}")
        admission = TimingAdmission(TimingAdmissionId(f"admission:{candidate.id}"), report, BackendId(str(self.backend)))
        outcome = AttemptOutcome(
            AttemptIdentity(ModelMethodId(str(identity.context.method_id)), identity.seed, identity.operation_family, identity.architecture, identity.suite, candidate.id, BackendId(str(self.backend))),
            candidate, identity.fidelity, max(candidate.required_vram_bytes * 2, 1), candidate.required_vram_bytes,
            0.0, 0.0, 0.0, reservation.estimate.expected_gpu_seconds,
            report if identity.fidelity in (Fidelity.MICRO, Fidelity.REPRESENTATIVE, Fidelity.FULL_TUNING) else None,
            admission if identity.fidelity in (Fidelity.MICRO, Fidelity.REPRESENTATIVE, Fidelity.FULL_TUNING) else None,
            failure,
        )
        value = self.score(candidate) if failure is None and identity.fidelity is Fidelity.FULL_TUNING and self.score is not None else None
        kind = ArtifactKind.FAILURE if failure is not None else ArtifactKind.RAW_MEASUREMENT
        artifact = make_artifact(kind, f"{identity.cache_key}:{failure}:{self.call_count}".encode())
        return StageEvaluation(identity, outcome, value, (artifact,), artifact.content_id if failure is not None else None)

    def cached(self, identity: SearchCacheIdentity, evaluation: StageEvaluation) -> StageEvaluation:
        if evaluation.identity != identity:
            raise GpuSearchError("cached evaluation identity mismatch")
        return evaluation

    def _failure(self, stage: Fidelity) -> EvaluationFailure | None:
        configured = self.stage_failures[tuple(Fidelity).index(stage)]
        return configured if configured is not None else self.failure if stage is _failure_stage(self.failure) else None


def _failure_stage(failure: EvaluationFailure | None) -> Fidelity | None:
    match failure:
        case None:
            return None
        case EvaluationFailure.REJECTED | EvaluationFailure.INFEASIBLE | EvaluationFailure.NONFINITE:
            return Fidelity.STATIC
        case EvaluationFailure.COMPILE:
            return Fidelity.COMPILE
        case EvaluationFailure.VERIFY | EvaluationFailure.OOM | EvaluationFailure.KERNEL_TIMEOUT:
            return Fidelity.MICRO
        case EvaluationFailure.MEASUREMENT_TIMEOUT:
            return Fidelity.REPRESENTATIVE
        case unreachable:
            assert_never(unreachable)


__all__ = ("DeterministicSyntheticEvaluator", "SearchEvaluator", "StageEvaluation")
