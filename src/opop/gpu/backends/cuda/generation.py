from __future__ import annotations

from math import ceil
from typing import assert_never

from opop.gpu.backends._emit_only import CandidateEmission, EmissionPlan, GenerationContext, emit_candidate
from opop.gpu.contracts import Backend, DType, LaunchSpec, NamedInt, ResourceUsage, ScheduleSpec
from opop.gpu.frontends import (
    LacesRwkv7Problem,
    SdpaPhase,
    SdpaProblem,
    lower_laces_rwkv7,
    lower_sdpa,
)
from opop.gpu.verify import limits_for_sm

from .templates import TemplateId, render_template


def _dtype_bytes(dtype: DType) -> int:
    match dtype:
        case DType.FP16 | DType.BF16:
            return 2
        case DType.FP32:
            return 4
        case unreachable:
            assert_never(unreachable)


def _tile(size: int) -> int | None:
    return next((value for value in (16, 32, 64, 128) if value >= size), None)


def generate_sdpa_candidates(
    problem: SdpaProblem,
    context: GenerationContext,
) -> tuple[CandidateEmission, ...]:
    if limits_for_sm(context.target_sm) is None:
        return ()
    match problem.phase:
        case SdpaPhase.FORWARD:
            return ()
        case SdpaPhase.FORWARD_BACKWARD:
            pass
        case unreachable:
            assert_never(unreachable)
    head_dim = _tile(problem.head_dim)
    if head_dim is None:
        return ()
    block_m, block_n, warps = 32, 32, 4
    rendered = render_template(
        TemplateId.SDPA_BACKWARD_BOUNDARY,
        {"BLOCK_M": block_m, "BLOCK_N": block_n, "HEAD_DIM": head_dim, "NUM_WARPS": warps},
    )
    schedule = ScheduleSpec(
        Backend.CUDA,
        (NamedInt("block_m", block_m), NamedInt("block_n", block_n), NamedInt("head_dim", head_dim)),
        LaunchSpec(
            (ceil(problem.query_length / block_m), ceil(problem.key_length / block_n), 1),
            (warps * 32, 1, 1),
            warps,
            1,
        ),
    )
    shared = (block_m + block_n) * head_dim * _dtype_bytes(problem.dtype)
    resources = ResourceUsage(32 + head_dim // 4, shared, warps * 32)
    region = lower_sdpa(problem)
    return (emit_candidate(EmissionPlan(region.id, schedule, resources, rendered), context),)


def generate_rwkv7_candidates(
    problem: LacesRwkv7Problem,
    context: GenerationContext,
) -> tuple[CandidateEmission, ...]:
    if limits_for_sm(context.target_sm) is None:
        return ()
    block_k, block_v = _tile(problem.key_dim), _tile(problem.value_dim)
    if block_k is None or block_v is None:
        return ()
    warps = 4
    rendered = render_template(
        TemplateId.RWKV7_STATE_BOUNDARY,
        {"BLOCK_K": block_k, "BLOCK_V": block_v, "NUM_WARPS": warps},
    )
    schedule = ScheduleSpec(
        Backend.CUDA,
        (NamedInt("block_k", block_k), NamedInt("block_v", block_v)),
        LaunchSpec(
            (problem.batch * problem.heads, ceil(problem.value_dim / block_v), 1),
            (warps * 32, 1, 1),
            warps,
            1,
        ),
    )
    resources = ResourceUsage(24 + block_k // 8 + block_v // 8, block_k * block_v * 4, warps * 32)
    region = lower_laces_rwkv7(problem)
    return (emit_candidate(EmissionPlan(region.id, schedule, resources, rendered), context),)
