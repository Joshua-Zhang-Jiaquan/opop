from __future__ import annotations

from dataclasses import dataclass
from typing import assert_never

from ._validation import require, require_enum, require_target_sm, require_unique
from .enums import Backend, CandidateMode, MemorySpace
from .ids import (
    CandidateId,
    ContentId,
    RegionId,
    TensorId,
    validate_content_id,
    validate_identifier,
)


@dataclass(frozen=True, slots=True)
class NamedInt:
    name: str
    value: int

    def __post_init__(self) -> None:
        validate_identifier(self.name, "schedule.parameter.name")
        require(self.value >= 1, "schedule.parameter.value", "must be positive")


@dataclass(frozen=True, slots=True)
class LaunchSpec:
    grid: tuple[int, int, int]
    block: tuple[int, int, int]
    num_warps: int
    num_stages: int

    def __post_init__(self) -> None:
        require(all(value >= 1 for value in self.grid), "launch.grid", "dimensions must be positive")
        require(all(value >= 1 for value in self.block), "launch.block", "dimensions must be positive")
        require(self.num_warps in {1, 2, 4, 8}, "launch.num_warps", "must be 1, 2, 4, or 8")
        require(self.num_stages >= 1, "launch.num_stages", "must be positive")


@dataclass(frozen=True, slots=True)
class ScheduleSpec:
    backend: Backend
    tiles: tuple[NamedInt, ...]
    launch: LaunchSpec

    def __post_init__(self) -> None:
        require_enum(self.backend, Backend, "schedule.backend")
        require_unique(tuple(tile.name for tile in self.tiles), "schedule.tiles")


@dataclass(frozen=True, slots=True)
class MemoryBuffer:
    id: str
    tensor_id: TensorId
    space: MemorySpace
    size_bytes: int
    alignment_bytes: int

    def __post_init__(self) -> None:
        require_enum(self.space, MemorySpace, "memory.buffer.space")
        validate_identifier(self.id, "memory.buffer.id")
        validate_identifier(self.tensor_id, "memory.buffer.tensor_id")
        require(self.size_bytes >= 1, "memory.buffer.size_bytes", "must be positive")
        require(self.alignment_bytes >= 1, "memory.buffer.alignment_bytes", "must be positive")
        require(
            self.alignment_bytes & (self.alignment_bytes - 1) == 0,
            "memory.buffer.alignment_bytes",
            "must be a power of two",
        )


@dataclass(frozen=True, slots=True)
class MemoryPlan:
    buffers: tuple[MemoryBuffer, ...]
    peak_bytes: int

    def __post_init__(self) -> None:
        require(self.peak_bytes >= 0, "memory.peak_bytes", "must be nonnegative")
        require_unique(tuple(buffer.id for buffer in self.buffers), "memory.buffers")
        largest = max((buffer.size_bytes for buffer in self.buffers), default=0)
        require(self.peak_bytes >= largest, "memory.peak_bytes", "must cover every buffer")


@dataclass(frozen=True, slots=True)
class ResourceUsage:
    registers_per_thread: int
    shared_memory_bytes: int
    threads_per_block: int

    def __post_init__(self) -> None:
        require(self.registers_per_thread >= 0, "resources.registers_per_thread", "must be nonnegative")
        require(self.shared_memory_bytes >= 0, "resources.shared_memory_bytes", "must be nonnegative")
        require(self.threads_per_block >= 1, "resources.threads_per_block", "must be positive")


@dataclass(frozen=True, slots=True)
class ResourceLimits:
    registers_per_thread: int
    shared_memory_bytes: int
    threads_per_block: int

    def __post_init__(self) -> None:
        require(1 <= self.registers_per_thread <= 255, "limits.registers_per_thread", "outside CUDA limits")
        require(self.shared_memory_bytes >= 0, "limits.shared_memory_bytes", "must be nonnegative")
        require(1 <= self.threads_per_block <= 1_024, "limits.threads_per_block", "outside CUDA limits")


@dataclass(frozen=True, slots=True)
class KernelCandidate:
    id: CandidateId
    region_id: RegionId
    target_sm: int
    schedule: ScheduleSpec
    memory_plan: MemoryPlan
    resources: ResourceUsage
    limits: ResourceLimits
    mode: CandidateMode
    source_id: ContentId | None
    binary_id: ContentId | None

    def __post_init__(self) -> None:
        require_enum(self.mode, CandidateMode, "candidate.mode")
        validate_identifier(self.id, "candidate.id")
        validate_identifier(self.region_id, "candidate.region_id")
        require_target_sm(self.target_sm)
        require(
            self.resources.registers_per_thread <= self.limits.registers_per_thread,
            "candidate.resources.registers_per_thread",
            "exceeds target limit",
        )
        require(
            self.resources.shared_memory_bytes <= self.limits.shared_memory_bytes,
            "candidate.resources.shared_memory_bytes",
            "exceeds target limit",
        )
        require(
            self.resources.threads_per_block <= self.limits.threads_per_block,
            "candidate.resources.threads_per_block",
            "exceeds target limit",
        )
        if self.source_id is not None:
            validate_content_id(self.source_id, "candidate.source_id")
        if self.binary_id is not None:
            validate_content_id(self.binary_id, "candidate.binary_id")
        match self.mode:
            case CandidateMode.EXECUTE:
                consistent = self.source_id is not None and self.binary_id is not None
            case CandidateMode.EMIT_ONLY:
                consistent = self.source_id is not None and self.binary_id is None
            case CandidateMode.UNAVAILABLE:
                consistent = self.source_id is None and self.binary_id is None
            case unreachable:
                assert_never(unreachable)
        require(consistent, "candidate.mode", "artifact identities are inconsistent with mode")
