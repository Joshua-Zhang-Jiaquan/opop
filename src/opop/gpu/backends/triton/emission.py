from __future__ import annotations

import hashlib
from dataclasses import dataclass
from enum import StrEnum, unique
from typing import assert_never

from opop.gpu.contracts import (
    CandidateId,
    CandidateMode,
    CapabilityMode,
    ContentId,
    EnvironmentManifest,
    KernelCandidate,
    MemoryPlan,
    RegionId,
    ResourceLimits,
    ResourceUsage,
    ScheduleSpec,
)
from opop.gpu.verify import limits_for_sm

from .compiler import TritonCompiler
from .errors import ScheduleValidationError
from .templates import RenderedSource, TemplateId, validate_rendered_source


@unique
class GenerationReason(StrEnum):
    CAPABILITY_DENIED = "capability_denied"
    COMPILER_UNAVAILABLE = "compiler_unavailable"
    TARGET_SM_MISMATCH = "target_sm_mismatch"
    UNSUPPORTED_TARGET_SM = "unsupported_target_sm"


@dataclass(frozen=True, slots=True)
class GenerationContext:
    target_sm: int
    environment: EnvironmentManifest
    compiler: TritonCompiler | None = None


@dataclass(frozen=True, slots=True)
class CandidateEmission:
    candidate: KernelCandidate
    source: str | None
    ptx_id: ContentId | None
    template_ids: tuple[TemplateId, ...]
    reason: GenerationReason | None


@dataclass(frozen=True, slots=True)
class EmissionPlan:
    region_id: RegionId
    schedule: ScheduleSpec
    resources: ResourceUsage
    rendered: RenderedSource


@unique
class _LocalMode(StrEnum):
    EMIT_ONLY = "emit_only"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True, slots=True)
class _Capability:
    mode: _LocalMode
    reason: GenerationReason | None


def _capability(context: GenerationContext) -> _Capability:
    if context.target_sm != context.environment.target_sm:
        return _Capability(_LocalMode.UNAVAILABLE, GenerationReason.TARGET_SM_MISMATCH)
    if limits_for_sm(context.target_sm) is None:
        return _Capability(_LocalMode.UNAVAILABLE, GenerationReason.UNSUPPORTED_TARGET_SM)
    by_name = {item.name: item.mode for item in context.environment.capabilities}
    match by_name.get("triton"):
        case None | CapabilityMode.UNAVAILABLE:
            return _Capability(_LocalMode.UNAVAILABLE, GenerationReason.CAPABILITY_DENIED)
        case CapabilityMode.EMIT_ONLY | CapabilityMode.EXECUTE:
            return _Capability(_LocalMode.EMIT_ONLY, GenerationReason.COMPILER_UNAVAILABLE)
        case unreachable:
            assert_never(unreachable)


def _source_id(source: str) -> ContentId:
    return ContentId(f"sha256:{hashlib.sha256(source.encode('utf-8')).hexdigest()}")


def emit_candidate(plan: EmissionPlan, context: GenerationContext) -> CandidateEmission:
    validate_rendered_source(plan.rendered)
    capability = _capability(context)
    source_id: ContentId | None = None
    source: str | None = None
    reason = capability.reason
    limit = limits_for_sm(context.target_sm)
    if limit is None:
        raise ScheduleValidationError("target_sm", "unsupported target")
    resources_eligible = (
        plan.resources.registers_per_thread <= limit.registers_per_thread
        and plan.resources.shared_memory_bytes <= limit.shared_memory_bytes
        and plan.resources.threads_per_block <= limit.threads_per_block
    )
    if not resources_eligible:
        raise ScheduleValidationError("resources", "exceeds target limits")
    match capability.mode:
        case _LocalMode.UNAVAILABLE:
            mode = CandidateMode.UNAVAILABLE
        case _LocalMode.EMIT_ONLY:
            mode = CandidateMode.EMIT_ONLY
            source = plan.rendered.source
            source_id = _source_id(source)
        case unreachable:
            assert_never(unreachable)
    identity = source_id or ContentId(
        f"sha256:{hashlib.sha256(repr(plan.schedule).encode('utf-8')).hexdigest()}",
    )
    candidate = KernelCandidate(
        CandidateId(f"candidate.triton.{str(identity)[7:23]}"),
        plan.region_id,
        context.target_sm,
        plan.schedule,
        MemoryPlan((), 0),
        plan.resources,
        ResourceLimits(
            limit.registers_per_thread,
            limit.shared_memory_bytes,
            limit.threads_per_block,
        ),
        mode,
        source_id,
        None,
    )
    return CandidateEmission(candidate, source, None, plan.rendered.template_ids, reason)
