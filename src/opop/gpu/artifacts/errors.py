from __future__ import annotations

from dataclasses import dataclass


class GpuArtifactError(Exception):
    pass


@dataclass(frozen=True, slots=True)
class ArtifactDecodeError(GpuArtifactError):
    detail: str

    def __str__(self) -> str:
        return f"invalid GPU artifact record: {self.detail}"


@dataclass(frozen=True, slots=True)
class ArtifactIntegrityError(GpuArtifactError):
    artifact_id: str
    detail: str

    def __str__(self) -> str:
        return f"GPU artifact {self.artifact_id} failed integrity: {self.detail}"


@dataclass(frozen=True, slots=True)
class ArtifactNotFoundError(GpuArtifactError):
    artifact_id: str

    def __str__(self) -> str:
        return f"GPU artifact {self.artifact_id} was not found"


@dataclass(frozen=True, slots=True)
class CacheCollisionError(GpuArtifactError):
    cache_key: str

    def __str__(self) -> str:
        return f"GPU evaluator cache collision at {self.cache_key}"


@dataclass(frozen=True, slots=True)
class JournalIntegrityError(GpuArtifactError):
    detail: str

    def __str__(self) -> str:
        return f"GPU attempt journal failed integrity: {self.detail}"


@dataclass(frozen=True, slots=True)
class DuplicateAttemptError(GpuArtifactError):
    attempt_id: str

    def __str__(self) -> str:
        return f"duplicate GPU attempt {self.attempt_id}"


@dataclass(frozen=True, slots=True)
class IncompleteFinalizationError(GpuArtifactError):
    detail: str = "campaign has no complete finalization record"

    def __str__(self) -> str:
        return self.detail


@dataclass(frozen=True, slots=True)
class DriftError(GpuArtifactError):
    field: str
    expected: str
    actual: str

    def __str__(self) -> str:
        return f"GPU replay {self.field} drift: expected {self.expected}, got {self.actual}"


@dataclass(frozen=True, slots=True)
class ReplayIntegrityError(GpuArtifactError):
    detail: str

    def __str__(self) -> str:
        return f"GPU replay failed integrity: {self.detail}"


@dataclass(frozen=True, slots=True)
class MissingRowsError(GpuArtifactError):
    case_ids: tuple[str, ...]

    def __str__(self) -> str:
        return f"sealed GPU replay is missing rows: {', '.join(self.case_ids)}"


@dataclass(frozen=True, slots=True)
class DuplicateRowsError(GpuArtifactError):
    case_ids: tuple[str, ...]

    def __str__(self) -> str:
        return f"sealed GPU replay has duplicate rows: {', '.join(self.case_ids)}"


@dataclass(frozen=True, slots=True)
class RejectedRowError(GpuArtifactError):
    case_id: str

    def __str__(self) -> str:
        return f"sealed GPU replay row {self.case_id} was not complete"


@dataclass(frozen=True, slots=True)
class FunctionalReplayError(GpuArtifactError):
    detail: str

    def __str__(self) -> str:
        return f"GPU functional replay failed: {self.detail}"
