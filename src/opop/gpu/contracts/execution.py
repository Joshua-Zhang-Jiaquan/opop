from __future__ import annotations

from dataclasses import dataclass

from ._validation import require, require_enum, require_target_sm, require_unique
from .candidates import NamedInt
from .enums import Backend
from .ids import (
    ContentId,
    EnvironmentId,
    RequestId,
    validate_content_id,
    validate_identifier,
)
from .manifests import FileDigest
from .tiers import (
    ClaimScope,
    EvidenceTier,
    IsolationTier,
    PerformanceClaimClass,
    performance_claim_allowed,
    scope_tiers,
)


@dataclass(frozen=True, slots=True)
class Entrypoint:
    name: str
    symbol: str
    backend: Backend

    def __post_init__(self) -> None:
        require_enum(self.backend, Backend, "entrypoint.backend")
        validate_identifier(self.name, "entrypoint.name")
        require(self.symbol != "", "entrypoint.symbol", "must not be empty")


@dataclass(frozen=True, slots=True)
class SourceManifest:
    files: tuple[FileDigest, ...]
    entrypoints: tuple[Entrypoint, ...]
    lineage_id: ContentId

    def __post_init__(self) -> None:
        require(len(self.files) > 0, "source.files", "must not be empty")
        require_unique(tuple(file.path for file in self.files), "source.files")
        require(len(self.entrypoints) > 0, "source.entrypoints", "must not be empty")
        require_unique(tuple(entrypoint.name for entrypoint in self.entrypoints), "source.entrypoints")
        validate_content_id(self.lineage_id, "source.lineage_id")


@dataclass(frozen=True, slots=True)
class BuildManifest:
    backend: Backend
    target_sm: int
    source_id: ContentId
    binary_id: ContentId
    environment_id: EnvironmentId

    def __post_init__(self) -> None:
        require_enum(self.backend, Backend, "build.backend")
        require_target_sm(self.target_sm)
        validate_content_id(self.source_id, "build.source_id")
        validate_content_id(self.binary_id, "build.binary_id")
        validate_identifier(self.environment_id, "build.environment_id")


@dataclass(frozen=True, slots=True)
class RuntimeArtifact:
    environment_id: EnvironmentId
    isolation: IsolationTier
    timeout_seconds: int

    def __post_init__(self) -> None:
        require_enum(self.isolation, IsolationTier, "runtime.isolation")
        validate_identifier(self.environment_id, "runtime.environment_id")
        require(self.timeout_seconds >= 1, "runtime.timeout_seconds", "must be positive")


@dataclass(frozen=True, slots=True)
class PackageManifest:
    members: tuple[FileDigest, ...]
    entrypoints: tuple[Entrypoint, ...]
    source_id: ContentId
    build_id: ContentId

    def __post_init__(self) -> None:
        require(len(self.members) > 0, "package.members", "must not be empty")
        require_unique(tuple(member.path for member in self.members), "package.members")
        require(len(self.entrypoints) > 0, "package.entrypoints", "must not be empty")
        require_unique(tuple(entrypoint.name for entrypoint in self.entrypoints), "package.entrypoints")
        validate_content_id(self.source_id, "package.source_id")
        validate_content_id(self.build_id, "package.build_id")


@dataclass(frozen=True, slots=True)
class ExecutionRequest:
    id: RequestId
    package_id: ContentId
    entrypoint: str
    arguments: tuple[NamedInt, ...]
    runtime: RuntimeArtifact
    tier: EvidenceTier

    def __post_init__(self) -> None:
        require_enum(self.tier, EvidenceTier, "request.tier")
        validate_identifier(self.id, "request.id")
        validate_content_id(self.package_id, "request.package_id")
        validate_identifier(self.entrypoint, "request.entrypoint")
        require_unique(tuple(argument.name for argument in self.arguments), "request.arguments")


@dataclass(frozen=True, slots=True)
class ExecutionResult:
    request_id: RequestId
    request_content_id: ContentId
    tier: EvidenceTier
    claim_scope: ClaimScope
    performance_claim: PerformanceClaimClass
    outputs: tuple[FileDigest, ...]

    def __post_init__(self) -> None:
        require_enum(self.tier, EvidenceTier, "result.tier")
        require_enum(self.claim_scope, ClaimScope, "result.claim_scope")
        require_enum(self.performance_claim, PerformanceClaimClass, "result.performance_claim")
        validate_identifier(self.request_id, "result.request_id")
        validate_content_id(self.request_content_id, "result.request_content_id")
        require_unique(tuple(output.path for output in self.outputs), "result.outputs")
        require(
            self.tier in scope_tiers(self.claim_scope),
            "result.claim_scope",
            "tier does not support the declared claim scope",
        )
        require(
            performance_claim_allowed(self.tier, self.performance_claim),
            "result.performance_claim",
            "exceeds the maximum claim class for the evidence tier",
        )

    @classmethod
    def fixture(
        cls,
        request_id: RequestId,
        request_content_id: ContentId,
        outputs: tuple[FileDigest, ...],
    ) -> ExecutionResult:
        return cls(
            request_id,
            request_content_id,
            EvidenceTier.T2,
            ClaimScope.FIXTURE,
            PerformanceClaimClass.NONE,
            outputs,
        )
