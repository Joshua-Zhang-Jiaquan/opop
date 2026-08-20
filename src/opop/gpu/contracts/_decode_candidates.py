from __future__ import annotations

from ._decode import JsonValue, Reader, integer_value
from .candidates import (
    KernelCandidate,
    LaunchSpec,
    MemoryBuffer,
    MemoryPlan,
    NamedInt,
    ResourceLimits,
    ResourceUsage,
    ScheduleSpec,
)
from .enums import Backend, CandidateMode, MemorySpace
from .errors import MalformedContractError
from .ids import CandidateId, ContentId, RegionId, TensorId


def _named_int(value: JsonValue, path: str) -> NamedInt:
    reader = Reader.exact(value, path, ("name", "value"))
    return NamedInt(reader.string("name"), reader.integer("value"))


def _launch(value: JsonValue, path: str) -> LaunchSpec:
    reader = Reader.exact(value, path, ("grid", "block", "num_warps", "num_stages"))
    grid_values = reader.array("grid")
    block_values = reader.array("block")
    if len(grid_values) != 3 or len(block_values) != 3:
        raise MalformedContractError(f"expected three launch dimensions at {path}")
    grid = (
        integer_value(grid_values[0], f"{path}.grid[0]"),
        integer_value(grid_values[1], f"{path}.grid[1]"),
        integer_value(grid_values[2], f"{path}.grid[2]"),
    )
    block = (
        integer_value(block_values[0], f"{path}.block[0]"),
        integer_value(block_values[1], f"{path}.block[1]"),
        integer_value(block_values[2], f"{path}.block[2]"),
    )
    return LaunchSpec(grid, block, reader.integer("num_warps"), reader.integer("num_stages"))


def _schedule(value: JsonValue, path: str) -> ScheduleSpec:
    reader = Reader.exact(value, path, ("backend", "tiles", "launch"))
    tiles = tuple(_named_int(item, f"{path}.tiles[{index}]") for index, item in enumerate(reader.array("tiles")))
    return ScheduleSpec(reader.enum("backend", Backend), tiles, _launch(reader.value("launch"), f"{path}.launch"))


def _buffer(value: JsonValue, path: str) -> MemoryBuffer:
    reader = Reader.exact(value, path, ("id", "tensor_id", "space", "size_bytes", "alignment_bytes"))
    return MemoryBuffer(
        reader.string("id"),
        TensorId(reader.string("tensor_id")),
        reader.enum("space", MemorySpace),
        reader.integer("size_bytes"),
        reader.integer("alignment_bytes"),
    )


def _memory_plan(value: JsonValue, path: str) -> MemoryPlan:
    reader = Reader.exact(value, path, ("buffers", "peak_bytes"))
    buffers = tuple(_buffer(item, f"{path}.buffers[{index}]") for index, item in enumerate(reader.array("buffers")))
    return MemoryPlan(buffers, reader.integer("peak_bytes"))


def _resource_usage(value: JsonValue, path: str) -> ResourceUsage:
    reader = Reader.exact(value, path, ("registers_per_thread", "shared_memory_bytes", "threads_per_block"))
    return ResourceUsage(reader.integer("registers_per_thread"), reader.integer("shared_memory_bytes"), reader.integer("threads_per_block"))


def _resource_limits(value: JsonValue, path: str) -> ResourceLimits:
    reader = Reader.exact(value, path, ("registers_per_thread", "shared_memory_bytes", "threads_per_block"))
    return ResourceLimits(reader.integer("registers_per_thread"), reader.integer("shared_memory_bytes"), reader.integer("threads_per_block"))


def decode_candidate(value: JsonValue) -> KernelCandidate:
    reader = Reader.exact(
        value,
        "$.payload",
        ("id", "region_id", "target_sm", "schedule", "memory_plan", "resources", "limits", "mode", "source_id", "binary_id"),
    )
    source = reader.optional_string("source_id")
    binary = reader.optional_string("binary_id")
    return KernelCandidate(
        CandidateId(reader.string("id")),
        RegionId(reader.string("region_id")),
        reader.integer("target_sm"),
        _schedule(reader.value("schedule"), "$.payload.schedule"),
        _memory_plan(reader.value("memory_plan"), "$.payload.memory_plan"),
        _resource_usage(reader.value("resources"), "$.payload.resources"),
        _resource_limits(reader.value("limits"), "$.payload.limits"),
        reader.enum("mode", CandidateMode),
        None if source is None else ContentId(source),
        None if binary is None else ContentId(binary),
    )
