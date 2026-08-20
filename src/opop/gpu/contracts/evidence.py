from __future__ import annotations

from dataclasses import dataclass
from typing import assert_never

from ._validation import require, require_enum, require_finite, require_unique
from .enums import CheckStatus, MeasurementStatus, PairOrder, VerificationStatus
from .ids import (
    CandidateId,
    ContentId,
    EnvironmentId,
    MeasurementId,
    SuiteId,
    VerificationReportId,
    validate_content_id,
    validate_identifier,
)


@dataclass(frozen=True, slots=True)
class VerificationCheck:
    name: str
    status: CheckStatus
    evidence_id: ContentId | None

    def __post_init__(self) -> None:
        require_enum(self.status, CheckStatus, "verification.check.status")
        validate_identifier(self.name, "verification.check.name")
        if self.evidence_id is not None:
            validate_content_id(self.evidence_id, "verification.check.evidence_id")


@dataclass(frozen=True, slots=True)
class VerificationReport:
    id: VerificationReportId
    candidate_id: CandidateId
    environment_id: EnvironmentId
    suite_id: SuiteId
    status: VerificationStatus
    checks: tuple[VerificationCheck, ...]
    reference_id: ContentId
    binary_id: ContentId
    tolerance_id: ContentId

    def __post_init__(self) -> None:
        require_enum(self.status, VerificationStatus, "verification.status")
        validate_identifier(self.id, "verification.id")
        validate_identifier(self.candidate_id, "verification.candidate_id")
        validate_identifier(self.environment_id, "verification.environment_id")
        validate_identifier(self.suite_id, "verification.suite_id")
        require(len(self.checks) > 0, "verification.checks", "must not be empty")
        require_unique(tuple(check.name for check in self.checks), "verification.checks")
        validate_content_id(self.reference_id, "verification.reference_id")
        validate_content_id(self.binary_id, "verification.binary_id")
        validate_content_id(self.tolerance_id, "verification.tolerance_id")
        statuses = {check.status for check in self.checks}
        match self.status:
            case VerificationStatus.PASS:
                consistent = statuses == {CheckStatus.PASS}
            case VerificationStatus.FAIL:
                consistent = CheckStatus.FAIL in statuses
            case VerificationStatus.INELIGIBLE:
                consistent = CheckStatus.UNAVAILABLE in statuses
            case unreachable:
                assert_never(unreachable)
        require(consistent, "verification.status", "does not agree with check outcomes")


@dataclass(frozen=True, slots=True)
class TimingPair:
    order: PairOrder
    baseline_ns: int
    candidate_ns: int

    def __post_init__(self) -> None:
        require_enum(self.order, PairOrder, "timing.order")
        require(self.baseline_ns >= 1, "timing.baseline_ns", "must be positive")
        require(self.candidate_ns >= 1, "timing.candidate_ns", "must be positive")


@dataclass(frozen=True, slots=True)
class Measurement:
    id: MeasurementId
    candidate_id: CandidateId
    suite_id: SuiteId
    environment_id: EnvironmentId
    status: MeasurementStatus
    pairs: tuple[TimingPair, ...]
    throughput_ratio: float
    gpu_seconds: float
    peak_memory_bytes: int

    def __post_init__(self) -> None:
        require_enum(self.status, MeasurementStatus, "measurement.status")
        validate_identifier(self.id, "measurement.id")
        validate_identifier(self.candidate_id, "measurement.candidate_id")
        validate_identifier(self.suite_id, "measurement.suite_id")
        validate_identifier(self.environment_id, "measurement.environment_id")
        require_finite(self.throughput_ratio, "measurement.throughput_ratio")
        require_finite(self.gpu_seconds, "measurement.gpu_seconds")
        require(self.gpu_seconds >= 0, "measurement.gpu_seconds", "must be nonnegative")
        require(self.peak_memory_bytes >= 0, "measurement.peak_memory_bytes", "must be nonnegative")
        match self.status:
            case MeasurementStatus.COMPLETE:
                consistent = len(self.pairs) > 0 and self.throughput_ratio > 0
            case MeasurementStatus.CANDIDATE_FAILURE | MeasurementStatus.ENVIRONMENT_INVALID:
                consistent = len(self.pairs) == 0 and self.throughput_ratio == 0
            case unreachable:
                assert_never(unreachable)
        require(consistent, "measurement.status", "does not agree with samples and ratio")


@dataclass(frozen=True, slots=True)
class LineageManifest:
    candidate_id: CandidateId
    parent_ids: tuple[CandidateId, ...]
    transformations: tuple[str, ...]
    seed: int
    generation: int

    def __post_init__(self) -> None:
        validate_identifier(self.candidate_id, "lineage.candidate_id")
        for parent_id in self.parent_ids:
            validate_identifier(parent_id, "lineage.parent_id")
        require_unique(self.parent_ids, "lineage.parent_ids")
        for transformation in self.transformations:
            validate_identifier(transformation, "lineage.transformation")
        require(self.seed >= 0, "lineage.seed", "must be nonnegative")
        require(self.generation >= 0, "lineage.generation", "must be nonnegative")
