from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum, unique
from itertools import product
from typing import assert_never

from opop.gpu.contracts import DType, ResourceUsage
from opop.gpu.frontends import LacesRwkv7Problem, SdpaProblem
from opop.gpu.verify import limits_for_sm

from .errors import ScheduleValidationError


@unique
class Rwkv7ScheduleKind(StrEnum):
    RECURRENT = "recurrent"
    CHUNK = "chunk"


@unique
class ScheduleReason(StrEnum):
    RESOURCE_LIMIT_EXCEEDED = "resource_limit_exceeded"
    UNSUPPORTED_TARGET_SM = "unsupported_target_sm"


@dataclass(frozen=True, slots=True)
class SdpaSchedule:
    block_m: int
    block_n: int
    head_dim_tile: int
    num_warps: int
    num_stages: int

    def __post_init__(self) -> None:
        _member("block_m", self.block_m, {16, 32, 64, 128})
        _member("block_n", self.block_n, {16, 32, 64, 128})
        _member("head_dim_tile", self.head_dim_tile, {16, 32, 64, 128, 256})
        _member("num_warps", self.num_warps, {2, 4, 8})
        _member("num_stages", self.num_stages, {2, 3, 4})


@dataclass(frozen=True, slots=True)
class Rwkv7Schedule:
    kind: Rwkv7ScheduleKind
    block_k: int
    block_v: int
    chunk_size: int
    num_warps: int
    num_stages: int

    def __post_init__(self) -> None:
        if type(self.kind) is not Rwkv7ScheduleKind:
            raise ScheduleValidationError("kind", "must be recurrent or chunk")
        _member("block_k", self.block_k, {16, 32, 64, 128})
        _member("block_v", self.block_v, {16, 32, 64, 128})
        _member("chunk_size", self.chunk_size, {1, 16, 32, 64})
        _member("num_warps", self.num_warps, {2, 4, 8})
        _member("num_stages", self.num_stages, {1, 2, 3})
        if self.kind is Rwkv7ScheduleKind.RECURRENT and self.chunk_size != 1:
            raise ScheduleValidationError("chunk_size", "recurrent schedules require one step")
        if self.kind is Rwkv7ScheduleKind.CHUNK and self.chunk_size == 1:
            raise ScheduleValidationError("chunk_size", "chunk schedules require at least 16 steps")


@dataclass(frozen=True, slots=True)
class ScheduleAssessment:
    resources: ResourceUsage
    eligible: bool
    reason: ScheduleReason | None


def _member(field: str, value: int, allowed: set[int]) -> None:
    if type(value) is not int or value not in allowed:
        choices = ", ".join(str(item) for item in sorted(allowed))
        raise ScheduleValidationError(field, f"must be one of {choices}")


def _dtype_bytes(dtype: DType) -> int:
    match dtype:
        case DType.FP16 | DType.BF16:
            return 2
        case DType.FP32:
            return 4
        case unreachable:
            assert_never(unreachable)


def _assessment(resources: ResourceUsage, target_sm: int) -> ScheduleAssessment:
    limit = limits_for_sm(target_sm)
    if limit is None:
        return ScheduleAssessment(resources, False, ScheduleReason.UNSUPPORTED_TARGET_SM)
    eligible = (
        resources.registers_per_thread <= limit.registers_per_thread
        and resources.shared_memory_bytes <= limit.shared_memory_bytes
        and resources.threads_per_block <= limit.threads_per_block
    )
    reason = None if eligible else ScheduleReason.RESOURCE_LIMIT_EXCEEDED
    return ScheduleAssessment(resources, eligible, reason)


def assess_sdpa_schedule(
    problem: SdpaProblem,
    schedule: SdpaSchedule,
    target_sm: int,
) -> ScheduleAssessment:
    element_bytes = _dtype_bytes(problem.dtype)
    shared = (schedule.block_m + 2 * schedule.block_n) * schedule.head_dim_tile * element_bytes
    registers = 24 + schedule.head_dim_tile // 4 + schedule.block_n // 16
    resources = ResourceUsage(registers, shared, schedule.num_warps * 32)
    return _assessment(resources, target_sm)


def assess_rwkv7_schedule(
    problem: LacesRwkv7Problem,
    schedule: Rwkv7Schedule,
    target_sm: int,
) -> ScheduleAssessment:
    state_bytes = schedule.block_k * schedule.block_v * 4
    match schedule.kind:
        case Rwkv7ScheduleKind.RECURRENT:
            shared = state_bytes
            registers = 20 + schedule.block_k // 8 + schedule.block_v // 4
        case Rwkv7ScheduleKind.CHUNK:
            stream_bytes = schedule.chunk_size * (schedule.block_k + schedule.block_v) * _dtype_bytes(problem.dtype)
            shared = state_bytes + stream_bytes
            registers = 28 + schedule.block_k // 8 + schedule.block_v // 4
        case unreachable:
            assert_never(unreachable)
    return _assessment(ResourceUsage(registers, shared, schedule.num_warps * 32), target_sm)


def enumerate_sdpa_schedules(problem: SdpaProblem, target_sm: int) -> tuple[SdpaSchedule, ...]:
    head_tiles = tuple(tile for tile in (16, 32, 64, 128, 256) if tile >= problem.head_dim)
    schedules = (
        SdpaSchedule(block_m, block_n, head_tile, warps, stages)
        for block_m, block_n, head_tile, warps, stages in product(
            (16, 32, 64), (16, 32, 64), head_tiles[:1], (2, 4), (2, 3),
        )
    )
    return tuple(
        schedule
        for schedule in schedules
        if assess_sdpa_schedule(problem, schedule, target_sm).eligible
    )


def _tile_for(size: int) -> int | None:
    return next((tile for tile in (16, 32, 64, 128) if tile >= size), None)


def enumerate_rwkv7_schedules(
    problem: LacesRwkv7Problem,
    target_sm: int,
) -> tuple[Rwkv7Schedule, ...]:
    block_k = _tile_for(problem.key_dim)
    block_v = _tile_for(problem.value_dim)
    if block_k is None or block_v is None:
        return ()
    recurrent = (
        Rwkv7Schedule(Rwkv7ScheduleKind.RECURRENT, block_k, block_v, 1, warps, 1)
        for warps in (2, 4)
    )
    chunks = (
        Rwkv7Schedule(Rwkv7ScheduleKind.CHUNK, block_k, block_v, chunk, warps, stages)
        for chunk, warps, stages in product((16, 32, 64), (4, 8), (2, 3))
        if chunk <= max(16, problem.sequence)
    )
    return tuple(
        schedule
        for schedule in (*recurrent, *chunks)
        if assess_rwkv7_schedule(problem, schedule, target_sm).eligible
    )
