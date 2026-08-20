from __future__ import annotations

from dataclasses import dataclass
from pathlib import PurePosixPath

from ._validation import require, require_enum, require_target_sm, require_unique
from .enums import CapabilityMode, SuitePhase
from .ids import (
    CheckpointId,
    ContentId,
    EnvironmentId,
    RegionId,
    SuiteCaseId,
    SuiteId,
    validate_content_id,
    validate_identifier,
)


@dataclass(frozen=True, slots=True)
class FileDigest:
    path: str
    size_bytes: int
    content_id: ContentId

    def __post_init__(self) -> None:
        parsed = PurePosixPath(self.path)
        require(self.path != "", "file.path", "must not be empty")
        require(not parsed.is_absolute(), "file.path", "must be relative")
        require(".." not in parsed.parts, "file.path", "parent traversal is forbidden")
        require("\\" not in self.path, "file.path", "must use canonical POSIX separators")
        require(self.size_bytes >= 0, "file.size_bytes", "must be nonnegative")
        validate_content_id(self.content_id, "file.content_id")


@dataclass(frozen=True, slots=True)
class PackageVersion:
    name: str
    version: str
    content_id: ContentId | None

    def __post_init__(self) -> None:
        validate_identifier(self.name, "package.name")
        require(self.version != "", "package.version", "must not be empty")
        if self.content_id is not None:
            validate_content_id(self.content_id, "package.content_id")


@dataclass(frozen=True, slots=True)
class Capability:
    name: str
    mode: CapabilityMode

    def __post_init__(self) -> None:
        require_enum(self.mode, CapabilityMode, "capability.mode")
        validate_identifier(self.name, "capability.name")


@dataclass(frozen=True, slots=True)
class EnvironmentManifest:
    id: EnvironmentId
    python_version: str
    platform: str
    target_sm: int
    driver_version: str
    cuda_version: str
    packages: tuple[PackageVersion, ...]
    capabilities: tuple[Capability, ...]

    def __post_init__(self) -> None:
        validate_identifier(self.id, "environment.id")
        require(self.python_version != "", "environment.python_version", "must not be empty")
        require(self.platform != "", "environment.platform", "must not be empty")
        require(self.driver_version != "", "environment.driver_version", "must not be empty")
        require(self.cuda_version != "", "environment.cuda_version", "must not be empty")
        require_target_sm(self.target_sm)
        require_unique(tuple(package.name for package in self.packages), "environment.packages")
        require_unique(tuple(capability.name for capability in self.capabilities), "environment.capabilities")


@dataclass(frozen=True, slots=True)
class CheckpointManifest:
    id: CheckpointId
    repository: str
    revision: str
    files: tuple[FileDigest, ...]
    config_id: ContentId
    code_id: ContentId

    def __post_init__(self) -> None:
        validate_identifier(self.id, "checkpoint.id")
        require(self.repository != "", "checkpoint.repository", "must not be empty")
        require(self.revision != "", "checkpoint.revision", "must not be empty")
        require(len(self.files) > 0, "checkpoint.files", "must not be empty")
        require_unique(tuple(file.path for file in self.files), "checkpoint.files")
        validate_content_id(self.config_id, "checkpoint.config_id")
        validate_content_id(self.code_id, "checkpoint.code_id")


@dataclass(frozen=True, slots=True)
class SuiteCase:
    id: SuiteCaseId
    region_id: RegionId
    seed: int

    def __post_init__(self) -> None:
        validate_identifier(self.id, "suite.case.id")
        validate_identifier(self.region_id, "suite.case.region_id")
        require(self.seed >= 0, "suite.case.seed", "must be nonnegative")


@dataclass(frozen=True, slots=True)
class SuiteManifest:
    id: SuiteId
    phase: SuitePhase
    protocol_id: ContentId
    cases: tuple[SuiteCase, ...]

    def __post_init__(self) -> None:
        require_enum(self.phase, SuitePhase, "suite.phase")
        validate_identifier(self.id, "suite.id")
        validate_content_id(self.protocol_id, "suite.protocol_id")
        require(len(self.cases) > 0, "suite.cases", "must not be empty")
        require_unique(tuple(case.id for case in self.cases), "suite.cases")
