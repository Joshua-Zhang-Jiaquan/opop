from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum, unique
from typing import TypeAlias

from opop.gpu.contracts import (
    Backend,
    CandidateId,
    ContentId,
    EnvironmentId,
    Measurement,
    MeasurementId,
    SuiteCaseId,
    SuiteId,
    TimingPair,
)

from .errors import InvalidObservationError


@unique
class CandidateFailureKind(StrEnum):
    UNSUPPORTED = "unsupported"
    INCORRECT = "incorrect"
    OOM = "oom"
    TIMEOUT = "timeout"
    FALLBACK = "fallback"


@unique
class ParityVerdict(StrEnum):
    PASS = "pass"
    FAIL = "fail"
    INCONCLUSIVE = "inconclusive"


@dataclass(frozen=True, slots=True)
class CampaignIdentity:
    suite_id: SuiteId
    environment_id: EnvironmentId
    backend: Backend
    baseline_binary_id: ContentId
    candidate_binary_id: ContentId


BenchmarkIdentity: TypeAlias = CampaignIdentity


@dataclass(frozen=True, slots=True)
class CaseIdentity(CampaignIdentity):
    case_id: SuiteCaseId


@dataclass(frozen=True, slots=True)
class MeasurementPolicy:
    warmup_count: int = 10
    pair_count: int = 50
    ab_pair_count: int = 25
    ba_pair_count: int = 25
    cooldown_seconds: int = 600
    max_attempts: int = 2


@dataclass(frozen=True, slots=True)
class EnvironmentSnapshot:
    utilization_percent: float
    temperature_c: float
    reset_or_xid: bool
    competing_process: bool

    def __post_init__(self) -> None:
        for field, value in (
            ("utilization_percent", self.utilization_percent),
            ("temperature_c", self.temperature_c),
        ):
            if not math.isfinite(value):
                raise InvalidObservationError(field, "must be finite")


@dataclass(frozen=True, slots=True)
class PairSample:
    pair: TimingPair
    identity: CampaignIdentity
    sm_clock_mhz: tuple[float, ...]
    maximum_temperature_c: float
    gpu_seconds: float
    peak_memory_bytes: int

    def __post_init__(self) -> None:
        if not self.sm_clock_mhz or any(not math.isfinite(value) or value <= 0 for value in self.sm_clock_mhz):
            raise InvalidObservationError("sm_clock_mhz", "must contain positive finite samples")
        if not math.isfinite(self.maximum_temperature_c):
            raise InvalidObservationError("maximum_temperature_c", "must be finite")
        if not math.isfinite(self.gpu_seconds) or self.gpu_seconds < 0:
            raise InvalidObservationError("gpu_seconds", "must be finite and nonnegative")
        if self.peak_memory_bytes < 0:
            raise InvalidObservationError("peak_memory_bytes", "must be nonnegative")


CompletePair: TypeAlias = PairSample


@dataclass(frozen=True, slots=True)
class WarmupReport:
    gpu_seconds: float
    peak_memory_bytes: int

    def __post_init__(self) -> None:
        if not math.isfinite(self.gpu_seconds) or self.gpu_seconds < 0:
            raise InvalidObservationError("gpu_seconds", "must be finite and nonnegative")
        if self.peak_memory_bytes < 0:
            raise InvalidObservationError("peak_memory_bytes", "must be nonnegative")


@dataclass(frozen=True, slots=True)
class CandidateFailure:
    kind: CandidateFailureKind
    gpu_seconds: float = 0.0
    peak_memory_bytes: int = 0

    def __post_init__(self) -> None:
        WarmupReport(self.gpu_seconds, self.peak_memory_bytes)


@dataclass(frozen=True, slots=True)
class EnvironmentInvalid:
    reason: str
    gpu_seconds: float = 0.0
    peak_memory_bytes: int = 0

    def __post_init__(self) -> None:
        WarmupReport(self.gpu_seconds, self.peak_memory_bytes)


PairOutcome: TypeAlias = PairSample | CandidateFailure | EnvironmentInvalid
WarmupOutcome: TypeAlias = WarmupReport | CandidateFailure | EnvironmentInvalid | None


@dataclass(frozen=True, slots=True)
class MeasurementRequest:
    measurement_id: MeasurementId
    candidate_id: CandidateId
    identity: CampaignIdentity
    seed: int

    def __post_init__(self) -> None:
        if self.seed < 0:
            raise InvalidObservationError("seed", "must be nonnegative")


@dataclass(frozen=True, slots=True)
class MeasuredCase:
    case_id: SuiteCaseId
    measurement: Measurement
    identity: CampaignIdentity
    attempts: int
    failure: CandidateFailureKind | None

    @property
    def case_identity(self) -> CaseIdentity:
        return CaseIdentity(
            self.identity.suite_id,
            self.identity.environment_id,
            self.identity.backend,
            self.identity.baseline_binary_id,
            self.identity.candidate_binary_id,
            self.case_id,
        )


@dataclass(frozen=True, slots=True)
class ParityScore:
    point_estimate: float
    lower_confidence_bound: float
    verdict: ParityVerdict


CaseRecord: TypeAlias = MeasuredCase
CampaignScore: TypeAlias = ParityScore
