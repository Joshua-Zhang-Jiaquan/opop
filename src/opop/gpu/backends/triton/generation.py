from __future__ import annotations

from math import ceil
from typing import assert_never

from opop.gpu.contracts import Backend, LaunchSpec, NamedInt, ScheduleSpec
from opop.gpu.frontends import (
    LacesRwkv7Problem,
    SdpaPhase,
    SdpaProblem,
    lower_laces_rwkv7,
    lower_sdpa,
)

from .emission import CandidateEmission, EmissionPlan, GenerationContext, emit_candidate
from .schedules import (
    Rwkv7Schedule,
    Rwkv7ScheduleKind,
    SdpaSchedule,
    assess_rwkv7_schedule,
    assess_sdpa_schedule,
    enumerate_rwkv7_schedules,
    enumerate_sdpa_schedules,
)
from .templates import TemplateId, render_template, render_templates


def _sdpa_schedule(problem: SdpaProblem, schedule: SdpaSchedule) -> ScheduleSpec:
    return ScheduleSpec(
        Backend.TRITON,
        (
            NamedInt("block_m", schedule.block_m),
            NamedInt("block_n", schedule.block_n),
            NamedInt("head_dim_tile", schedule.head_dim_tile),
        ),
        LaunchSpec(
            (ceil(problem.query_length / schedule.block_m), problem.batch * problem.query_heads, 1),
            (schedule.num_warps * 32, 1, 1),
            schedule.num_warps,
            schedule.num_stages,
        ),
    )


def generate_sdpa_candidates(
    problem: SdpaProblem,
    context: GenerationContext,
) -> tuple[CandidateEmission, ...]:
    region = lower_sdpa(problem)
    emissions: list[CandidateEmission] = []
    for schedule in enumerate_sdpa_schedules(problem, context.target_sm):
        assessment = assess_sdpa_schedule(problem, schedule, context.target_sm)
        if not assessment.eligible:
            continue
        bindings = {
            "BLOCK_M": schedule.block_m,
            "BLOCK_N": schedule.block_n,
            "HEAD_DIM_TILE": schedule.head_dim_tile,
            "NUM_WARPS": schedule.num_warps,
            "NUM_STAGES": schedule.num_stages,
            "CAUSAL": problem.causal,
        }
        match problem.phase:
            case SdpaPhase.FORWARD:
                template_ids: tuple[TemplateId, ...] = (TemplateId.SDPA_FORWARD,)
            case SdpaPhase.FORWARD_BACKWARD:
                template_ids = (TemplateId.SDPA_FORWARD, TemplateId.SDPA_BACKWARD)
            case unreachable:
                assert_never(unreachable)
        rendered = render_templates(template_ids, bindings)
        plan = EmissionPlan(
            region.id,
            _sdpa_schedule(problem, schedule),
            assessment.resources,
            rendered,
        )
        emissions.append(emit_candidate(plan, context))
    return tuple(emissions)


def _rwkv_schedule(problem: LacesRwkv7Problem, schedule: Rwkv7Schedule) -> ScheduleSpec:
    return ScheduleSpec(
        Backend.TRITON,
        (
            NamedInt("block_k", schedule.block_k),
            NamedInt("block_v", schedule.block_v),
            NamedInt("chunk_size", schedule.chunk_size),
        ),
        LaunchSpec(
            (problem.batch * problem.heads, ceil(problem.value_dim / schedule.block_v), 1),
            (schedule.num_warps * 32, 1, 1),
            schedule.num_warps,
            schedule.num_stages,
        ),
    )


def generate_rwkv7_candidates(
    problem: LacesRwkv7Problem,
    context: GenerationContext,
) -> tuple[CandidateEmission, ...]:
    region = lower_laces_rwkv7(problem)
    emissions: list[CandidateEmission] = []
    for schedule in enumerate_rwkv7_schedules(problem, context.target_sm):
        assessment = assess_rwkv7_schedule(problem, schedule, context.target_sm)
        if not assessment.eligible:
            continue
        match schedule.kind:
            case Rwkv7ScheduleKind.RECURRENT:
                template_id = TemplateId.RWKV7_RECURRENT
            case Rwkv7ScheduleKind.CHUNK:
                template_id = TemplateId.RWKV7_CHUNK
            case unreachable:
                assert_never(unreachable)
        rendered = render_template(
            template_id,
            {
                "BLOCK_K": schedule.block_k,
                "BLOCK_V": schedule.block_v,
                "CHUNK_SIZE": schedule.chunk_size,
                "NUM_WARPS": schedule.num_warps,
                "NUM_STAGES": schedule.num_stages,
            },
        )
        plan = EmissionPlan(
            region.id,
            _rwkv_schedule(problem, schedule),
            assessment.resources,
            rendered,
        )
        emissions.append(emit_candidate(plan, context))
    return tuple(emissions)
