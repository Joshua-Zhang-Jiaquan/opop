from __future__ import annotations

from ._decode import JsonValue, Reader
from .enums import OperationKind
from .fusion import EagerPlanSpec, EagerPlanStep, FusionMetrics
from .ids import OperationId, RegionId, TensorId


def _eager_step(value: JsonValue, path: str) -> EagerPlanStep:
    reader = Reader.exact(value, path, ("operation_id", "kind", "output", "materializes_intermediate"))
    return EagerPlanStep(
        OperationId(reader.string("operation_id")),
        reader.enum("kind", OperationKind),
        TensorId(reader.string("output")),
        reader.boolean("materializes_intermediate"),
    )


def decode_eager_plan(value: JsonValue) -> EagerPlanSpec:
    reader = Reader.exact(value, "$.payload", ("region_id", "steps", "kernel_count"))
    steps = tuple(
        _eager_step(item, f"$.payload.steps[{index}]")
        for index, item in enumerate(reader.array("steps"))
    )
    return EagerPlanSpec(RegionId(reader.string("region_id")), steps, reader.integer("kernel_count"))


def decode_fusion_metrics(value: JsonValue) -> FusionMetrics:
    reader = Reader.exact(
        value,
        "$.payload",
        ("region_id", "fused_kernel_count", "eager_kernel_count", "estimated_bytes_moved_removed"),
    )
    return FusionMetrics(
        RegionId(reader.string("region_id")),
        reader.integer("fused_kernel_count"),
        reader.integer("eager_kernel_count"),
        reader.number("estimated_bytes_moved_removed"),
    )
