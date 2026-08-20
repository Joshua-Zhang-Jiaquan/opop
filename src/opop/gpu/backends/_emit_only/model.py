from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum, unique
from typing import Protocol, TypeAlias

from opop.gpu.contracts import (
    Backend,
    ContentId,
    EnvironmentManifest,
    KernelCandidate,
    RegionId,
    ResourceUsage,
    ScheduleSpec,
)

BindingValue: TypeAlias = bool | int
BindingInput: TypeAlias = BindingValue | str


@dataclass(frozen=True, slots=True)
class BackendMetadata:
    backend: Backend
    toolchain_name: str
    toolchain_version: str
    artifact_id: ContentId | None
    template_set_id: ContentId


@dataclass(frozen=True, slots=True)
class CompilerRequest:
    source: str
    source_id: ContentId
    target_sm: int
    schedule: ScheduleSpec


class Compiler(Protocol):
    def compile(self, request: CompilerRequest) -> str: ...


@unique
class GenerationReason(StrEnum):
    CAPABILITY_DENIED = "capability_denied"
    CAPABILITY_EMIT_ONLY = "capability_emit_only"
    COMPILER_UNAVAILABLE = "compiler_unavailable"
    EXECUTION_DISABLED = "execution_disabled"
    SANDBOX_UNAVAILABLE = "sandbox_unavailable"
    SANITIZER_UNAVAILABLE = "sanitizer_unavailable"
    TARGET_SM_MISMATCH = "target_sm_mismatch"


@dataclass(frozen=True, slots=True)
class GenerationContext:
    target_sm: int
    environment: EnvironmentManifest
    compiler: Compiler | None = None
    sanitizer_available: bool = False


@dataclass(frozen=True, slots=True)
class RenderedSource:
    metadata: BackendMetadata
    template_key: str
    bindings: tuple[tuple[str, BindingValue], ...]
    source: str
    seal_id: ContentId


@dataclass(frozen=True, slots=True)
class EmissionPlan:
    region_id: RegionId
    schedule: ScheduleSpec
    resources: ResourceUsage
    rendered: RenderedSource


@dataclass(frozen=True, slots=True)
class CandidateEmission:
    candidate: KernelCandidate
    source: str | None
    metadata: BackendMetadata
    template_key: str
    reason: GenerationReason
    ptx_id: ContentId | None = None
    binary_id: ContentId | None = None
