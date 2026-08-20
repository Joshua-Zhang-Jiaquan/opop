from __future__ import annotations

import hashlib
from math import prod
from typing import assert_never

from opop.gpu.contracts import (
    Backend,
    CandidateId,
    CandidateMode,
    CapabilityMode,
    ContentId,
    KernelCandidate,
    MemoryPlan,
    ResourceLimits,
)
from opop.gpu.verify import limits_for_sm

from .errors import BackendValidationError
from .model import CandidateEmission, EmissionPlan, GenerationContext, GenerationReason, RenderedSource


def _source_id(source: str) -> ContentId:
    return ContentId(f"sha256:{hashlib.sha256(source.encode('utf-8')).hexdigest()}")


def _validate_source(rendered: RenderedSource) -> None:
    match rendered.metadata.backend:
        case Backend.CUTE:
            from opop.gpu.backends.cute.templates import validate_rendered_source
        case Backend.CUDA:
            from opop.gpu.backends.cuda.templates import validate_rendered_source
        case Backend.TRITON | Backend.REFERENCE:
            raise BackendValidationError("backend", "is not an emit-only plugin")
        case unreachable:
            assert_never(unreachable)
    validate_rendered_source(rendered)


def _reason(plan: EmissionPlan, context: GenerationContext) -> tuple[CandidateMode, GenerationReason]:
    if context.target_sm != context.environment.target_sm:
        return CandidateMode.UNAVAILABLE, GenerationReason.TARGET_SM_MISMATCH
    by_name = {capability.name: capability.mode for capability in context.environment.capabilities}
    match by_name.get(plan.rendered.metadata.backend.value):
        case None | CapabilityMode.UNAVAILABLE:
            return CandidateMode.UNAVAILABLE, GenerationReason.CAPABILITY_DENIED
        case CapabilityMode.EMIT_ONLY:
            return CandidateMode.EMIT_ONLY, GenerationReason.CAPABILITY_EMIT_ONLY
        case CapabilityMode.EXECUTE:
            pass
        case unreachable:
            assert_never(unreachable)
    if by_name.get("sandbox") is not CapabilityMode.EXECUTE:
        return CandidateMode.EMIT_ONLY, GenerationReason.SANDBOX_UNAVAILABLE
    if context.compiler is None:
        return CandidateMode.EMIT_ONLY, GenerationReason.COMPILER_UNAVAILABLE
    if not context.sanitizer_available:
        return CandidateMode.EMIT_ONLY, GenerationReason.SANITIZER_UNAVAILABLE
    return CandidateMode.EMIT_ONLY, GenerationReason.EXECUTION_DISABLED


def _validate_plan(plan: EmissionPlan, context: GenerationContext) -> ResourceLimits:
    _validate_source(plan.rendered)
    metadata = plan.rendered.metadata
    if plan.schedule.backend is not metadata.backend:
        raise BackendValidationError("schedule.backend", "does not match sealed template backend")
    limit = limits_for_sm(context.target_sm)
    if limit is None:
        raise BackendValidationError("target_sm", "unsupported target")
    launch = plan.schedule.launch
    if prod(launch.block) != plan.resources.threads_per_block:
        raise BackendValidationError("schedule.launch", "thread count does not match resource usage")
    bindings = dict(plan.rendered.bindings)
    expected_tiles = tuple(sorted((name.lower(), value) for name, value in bindings.items() if name != "NUM_WARPS"))
    observed_tiles = tuple(sorted((tile.name, tile.value) for tile in plan.schedule.tiles))
    if observed_tiles != expected_tiles or bindings.get("NUM_WARPS") != launch.num_warps:
        raise BackendValidationError("schedule.tiles", "does not match sealed template bindings")
    eligible = (
        plan.resources.registers_per_thread <= limit.registers_per_thread
        and plan.resources.shared_memory_bytes <= limit.shared_memory_bytes
        and plan.resources.threads_per_block <= limit.threads_per_block
    )
    if not eligible:
        raise BackendValidationError("resources", "exceeds target limits")
    return ResourceLimits(limit.registers_per_thread, limit.shared_memory_bytes, limit.threads_per_block)


def emit_candidate(plan: EmissionPlan, context: GenerationContext) -> CandidateEmission:
    limits = _validate_plan(plan, context)
    mode, reason = _reason(plan, context)
    source = plan.rendered.source if mode is CandidateMode.EMIT_ONLY else None
    source_id = _source_id(source) if source is not None else None
    identity = _source_id(repr((plan.region_id, plan.schedule, source_id or plan.rendered.seal_id)))
    backend = plan.rendered.metadata.backend
    candidate = KernelCandidate(
        CandidateId(f"candidate.{backend.value}.{str(identity)[7:23]}"),
        plan.region_id,
        context.target_sm,
        plan.schedule,
        MemoryPlan((), 0),
        plan.resources,
        limits,
        mode,
        source_id,
        None,
    )
    return CandidateEmission(candidate, source, plan.rendered.metadata, plan.rendered.template_key, reason)
