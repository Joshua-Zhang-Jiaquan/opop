from __future__ import annotations

from dataclasses import dataclass

from opop.gpu.contracts import SuiteCaseId


class GpuBenchError(Exception):
    pass


@dataclass(frozen=True, slots=True)
class InvalidObservationError(GpuBenchError):
    field: str
    detail: str

    def __str__(self) -> str:
        return f"invalid benchmark observation {self.field}: {self.detail}"


@dataclass(frozen=True, slots=True)
class IdentityMismatchError(GpuBenchError):
    field: str
    expected: str
    actual: str

    def __str__(self) -> str:
        return f"benchmark {self.field} mismatch: expected {self.expected}, got {self.actual}"


class SuiteIdentityMismatchError(IdentityMismatchError):
    pass


class BackendIdentityMismatchError(IdentityMismatchError):
    pass


class EnvironmentIdentityMismatchError(IdentityMismatchError):
    pass


class BinaryIdentityMismatchError(IdentityMismatchError):
    pass


@dataclass(frozen=True, slots=True)
class MissingCaseError(GpuBenchError):
    case_ids: tuple[SuiteCaseId, ...]

    def __str__(self) -> str:
        return f"missing benchmark cases: {', '.join(self.case_ids)}"


@dataclass(frozen=True, slots=True)
class UnknownCaseError(GpuBenchError):
    case_ids: tuple[SuiteCaseId, ...]

    def __str__(self) -> str:
        return f"unknown benchmark cases: {', '.join(self.case_ids)}"


@dataclass(frozen=True, slots=True)
class DuplicateCaseError(GpuBenchError):
    case_ids: tuple[SuiteCaseId, ...]

    def __str__(self) -> str:
        return f"duplicate benchmark cases: {', '.join(self.case_ids)}"


@dataclass(frozen=True, slots=True)
class IncompleteCaseError(GpuBenchError):
    case_id: SuiteCaseId
    detail: str

    def __str__(self) -> str:
        return f"incomplete benchmark case {self.case_id}: {self.detail}"
