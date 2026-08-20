from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum, unique
from typing import Final, NewType, assert_never


ProposalId = NewType("ProposalId", str)
LineageId = NewType("LineageId", str)
ModelMethodId = NewType("ModelMethodId", str)
BackendId = NewType("BackendId", str)
VerificationReportId = NewType("VerificationReportId", str)
TimingAdmissionId = NewType("TimingAdmissionId", str)

ALLOWED_SEEDS: Final[tuple[int, int, int]] = (17, 29, 43)
COMPILE_TIMEOUT_SECONDS: Final[float] = 120.0
KERNEL_TIMEOUT_SECONDS: Final[float] = 10.0
MEASUREMENT_TIMEOUT_SECONDS: Final[float] = 180.0
VRAM_FRACTION: Final[float] = 0.9
NONIMPROVEMENT_LIMIT: Final[int] = 20


@unique
class Architecture(StrEnum):
    SM89 = "sm89"
    H100 = "h100"
    H200 = "h200"


@unique
class OperationFamily(StrEnum):
    FUSION = "fusion"
    MATMUL = "matmul"
    ATTENTION = "attention"
    RECURRENCE = "recurrence"


@unique
class SearchSuite(StrEnum):
    TUNING = "tuning"
    HELD_OUT = "held_out"


@unique
class Fidelity(StrEnum):
    STATIC = "static"
    COMPILE = "compile"
    MICRO = "micro"
    REPRESENTATIVE = "representative"
    FULL_TUNING = "full_tuning"


@unique
class EvaluationFailure(StrEnum):
    REJECTED = "rejected"
    INFEASIBLE = "infeasible"
    COMPILE = "compile"
    VERIFY = "verify"
    OOM = "oom"
    KERNEL_TIMEOUT = "kernel_timeout"
    MEASUREMENT_TIMEOUT = "measurement_timeout"
    NONFINITE = "nonfinite"


@unique
class StopReason(StrEnum):
    EXHAUSTED = "exhausted"
    PROPOSAL_CAP = "proposal_cap"
    COMPILE_CAP = "compile_cap"
    MICRO_CAP = "micro_cap"
    REPRESENTATIVE_CAP = "representative_cap"
    FULL_CAP = "full_cap"
    GPU_SECONDS_CAP = "gpu_seconds_cap"
    VRAM_CAP = "vram_cap"
    STAGNATION = "stagnation"


class GpuSearchError(ValueError):
    """Typed boundary rejection for GPU search requests."""


@dataclass(frozen=True, slots=True)
class CandidateParameters:
    id: str
    tile_m: int
    tile_n: int
    stages: int

    def __post_init__(self) -> None:
        if not self.id or min(self.tile_m, self.tile_n, self.stages) < 1:
            raise GpuSearchError("candidate parameters are invalid")

    @property
    def required_vram_bytes(self) -> int:
        return self.tile_m * self.tile_n * self.stages * 1024


@dataclass(frozen=True, slots=True)
class SearchBudget:
    proposals: int = 192
    compiles: int = 96
    micro: int = 48
    representative: int = 24
    full_evaluations: int = 8
    gpu_seconds: float = 3600.0
    compile_timeout_seconds: float = COMPILE_TIMEOUT_SECONDS
    kernel_timeout_seconds: float = KERNEL_TIMEOUT_SECONDS
    measurement_timeout_seconds: float = MEASUREMENT_TIMEOUT_SECONDS
    vram_fraction: float = VRAM_FRACTION
    nonimprovement_limit: int = NONIMPROVEMENT_LIMIT

    def __post_init__(self) -> None:
        numeric = (self.proposals, self.compiles, self.micro, self.representative, self.full_evaluations)
        if min(numeric) < 1 or not math.isfinite(self.gpu_seconds) or self.gpu_seconds <= 0:
            raise GpuSearchError("budget limits must be positive and finite")
        if (self.compile_timeout_seconds, self.kernel_timeout_seconds, self.measurement_timeout_seconds) != (
            COMPILE_TIMEOUT_SECONDS, KERNEL_TIMEOUT_SECONDS, MEASUREMENT_TIMEOUT_SECONDS
        ) or self.vram_fraction != VRAM_FRACTION or self.nonimprovement_limit != NONIMPROVEMENT_LIMIT:
            raise GpuSearchError("search timeout, VRAM, and stagnation limits are sealed")


@dataclass(frozen=True, slots=True)
class Counters:
    proposals: int = 0
    compiles: int = 0
    micro: int = 0
    representative: int = 0
    full_evaluations: int = 0
    gpu_seconds: float = 0.0

    def __post_init__(self) -> None:
        values = (self.proposals, self.compiles, self.micro, self.representative, self.full_evaluations)
        if min(values) < 0 or not math.isfinite(self.gpu_seconds) or self.gpu_seconds < 0:
            raise GpuSearchError("counters must be finite and nonnegative")


@dataclass(frozen=True, slots=True)
class AttemptIdentity:
    model_method_id: ModelMethodId
    seed: int
    operation_family: OperationFamily
    architecture: Architecture
    suite: SearchSuite
    candidate_id: str
    backend_id: BackendId

    def __post_init__(self) -> None:
        if not self.model_method_id or self.seed not in ALLOWED_SEEDS or not self.candidate_id or not self.backend_id:
            raise GpuSearchError("attempt identity is invalid")


@dataclass(frozen=True, slots=True)
class TimingAdmission:
    id: TimingAdmissionId
    verification_report_id: VerificationReportId
    backend_id: BackendId


@dataclass(frozen=True, slots=True)
class AttemptOutcome:
    identity: AttemptIdentity
    candidate: CandidateParameters
    stage: Fidelity
    initial_free_vram_bytes: int
    candidate_actual_vram_bytes: int
    compile_seconds: float
    kernel_seconds: float
    measurement_seconds: float
    gpu_seconds: float
    verification_report_id: VerificationReportId | None
    timing_admission: TimingAdmission | None
    failure: EvaluationFailure | None

    def __post_init__(self) -> None:
        if self.candidate.id != self.identity.candidate_id or min(self.initial_free_vram_bytes, self.candidate_actual_vram_bytes) < 0:
            raise GpuSearchError("attempt candidate or VRAM is invalid")
        metrics = (self.compile_seconds, self.kernel_seconds, self.measurement_seconds, self.gpu_seconds)
        if not all(math.isfinite(value) and value >= 0 for value in metrics):
            raise GpuSearchError("metrics must be finite and nonnegative")
        if self.candidate_actual_vram_bytes > self.initial_free_vram_bytes * VRAM_FRACTION:
            raise GpuSearchError("candidate exceeds 90% initial-free VRAM")
        _validate_stage_metrics(self.stage, self.compile_seconds, self.kernel_seconds, self.measurement_seconds)
        if self.failure is None:
            timeout = _timeout_failure(self.stage, self.compile_seconds, self.kernel_seconds, self.measurement_seconds)
            if timeout is not None:
                object.__setattr__(self, "failure", timeout)


def _validate_stage_metrics(stage: Fidelity, compile_seconds: float, kernel_seconds: float, measurement_seconds: float) -> None:
    match stage:
        case Fidelity.STATIC:
            if compile_seconds != 0 or kernel_seconds != 0 or measurement_seconds != 0:
                raise GpuSearchError("static stage has irrelevant duration")
        case Fidelity.COMPILE:
            if kernel_seconds != 0 or measurement_seconds != 0:
                raise GpuSearchError("compile stage has irrelevant duration")
        case Fidelity.MICRO:
            if measurement_seconds != 0:
                raise GpuSearchError("micro stage has irrelevant duration")
        case Fidelity.REPRESENTATIVE | Fidelity.FULL_TUNING:
            return
        case unreachable:
            assert_never(unreachable)


def _timeout_failure(stage: Fidelity, compile_seconds: float, kernel_seconds: float, measurement_seconds: float) -> EvaluationFailure | None:
    match stage:
        case Fidelity.STATIC:
            return None
        case Fidelity.COMPILE:
            return EvaluationFailure.COMPILE if compile_seconds > COMPILE_TIMEOUT_SECONDS else None
        case Fidelity.MICRO:
            return EvaluationFailure.KERNEL_TIMEOUT if kernel_seconds > KERNEL_TIMEOUT_SECONDS else None
        case Fidelity.REPRESENTATIVE | Fidelity.FULL_TUNING:
            return EvaluationFailure.MEASUREMENT_TIMEOUT if measurement_seconds > MEASUREMENT_TIMEOUT_SECONDS else None
        case unreachable:
            assert_never(unreachable)


@dataclass(frozen=True, slots=True)
class Lineage:
    id: LineageId
    parent_id: ProposalId | None
    generation: int
    rewrite: str


@dataclass(frozen=True, slots=True)
class Incumbent:
    candidate: CandidateParameters
    score: float
    lineage: Lineage


@dataclass(frozen=True, slots=True)
class JournalRow:
    proposal_id: ProposalId
    candidate: CandidateParameters
    lineage: Lineage
    fidelities: tuple[Fidelity, ...]
    failure: EvaluationFailure | None
    score: float | None
