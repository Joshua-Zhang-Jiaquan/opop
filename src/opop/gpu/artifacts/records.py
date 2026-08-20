from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum, unique
from typing import NewType, TypeAlias

from .errors import JournalIntegrityError

ArtifactId = NewType("ArtifactId", str)
AttemptId = NewType("AttemptId", str)
CacheKey = NewType("CacheKey", str)
CampaignId = NewType("CampaignId", str)


@unique
class ArtifactKind(StrEnum):
    MANIFEST = "manifest"
    PROPOSAL = "proposal"
    VERIFICATION_REPORT = "verification_report"
    COMPILER_LOG = "compiler_log"
    SOURCE = "source"
    BINARY = "binary"
    RAW_MEASUREMENT = "raw_measurement"
    LINEAGE = "lineage"
    FAILURE = "failure"
    INCUMBENT = "incumbent"


@unique
class AttemptStatus(StrEnum):
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    REJECTED = "rejected"
    INTERRUPTED = "interrupted"


@dataclass(frozen=True, slots=True)
class ArtifactRecord:
    content_id: ArtifactId
    kind: ArtifactKind
    payload: bytes


@dataclass(frozen=True, slots=True)
class CacheIdentity:
    semantic_id: ArtifactId
    schedule_id: ArtifactId
    environment_id: ArtifactId
    compiler_id: ArtifactId
    input_id: ArtifactId
    backend_id: ArtifactId


@dataclass(frozen=True, slots=True)
class AttemptRecord:
    sequence: int
    attempt_id: AttemptId
    cache_identity: CacheIdentity
    status: AttemptStatus
    artifact_ids: tuple[ArtifactId, ...]
    raw_measurement_ids: tuple[ArtifactId, ...]
    failure_id: ArtifactId | None

    def __post_init__(self) -> None:
        if self.sequence < 0:
            raise JournalIntegrityError("attempt sequence must be nonnegative")
        if not self.attempt_id:
            raise JournalIntegrityError("attempt ID must not be empty")
        if len(set(self.artifact_ids)) != len(self.artifact_ids):
            raise JournalIntegrityError("attempt artifact IDs must be unique")
        if any(item not in self.artifact_ids for item in self.raw_measurement_ids):
            raise JournalIntegrityError("raw measurements must be retained as attempt artifacts")
        failed = self.status in {
            AttemptStatus.FAILED,
            AttemptStatus.REJECTED,
            AttemptStatus.INTERRUPTED,
        }
        if failed and (self.failure_id is None or self.failure_id not in self.artifact_ids):
            raise JournalIntegrityError("failed, rejected, and interrupted attempts require retained failure data")
        if not failed and self.failure_id is not None:
            raise JournalIntegrityError("successful attempts cannot carry failure data")


@dataclass(frozen=True, slots=True)
class FinalizationRecord:
    sequence: int
    campaign_id: CampaignId
    attempt_ids: tuple[AttemptId, ...]
    raw_measurement_ids: tuple[ArtifactId, ...]
    incumbent_id: ArtifactId | None
    journal_id: ArtifactId


JournalRecord: TypeAlias = AttemptRecord | FinalizationRecord
