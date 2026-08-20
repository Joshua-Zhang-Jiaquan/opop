from __future__ import annotations

from dataclasses import dataclass
from typing import TypeAlias, assert_never

from ._validation import require, require_enum, require_finite, require_unique
from .enums import OperationKind, RegionKind
from .ids import OperationId, RegionId, TensorId, validate_identifier
from .tensors import TensorSpec

AttributeValue: TypeAlias = str | int | float | bool


@dataclass(frozen=True, slots=True)
class OperationAttribute:
    name: str
    value: AttributeValue

    def __post_init__(self) -> None:
        validate_identifier(self.name, "operation.attribute.name")
        match self.value:
            case float():
                require_finite(self.value, f"operation.attribute.{self.name}")
            case bool() | int() | str():
                pass
            case unreachable:
                assert_never(unreachable)


@dataclass(frozen=True, slots=True)
class SemanticOperation:
    id: OperationId
    kind: OperationKind
    inputs: tuple[TensorId, ...]
    outputs: tuple[TensorId, ...]
    attributes: tuple[OperationAttribute, ...] = ()

    def __post_init__(self) -> None:
        require_enum(self.kind, OperationKind, "operation.kind")
        validate_identifier(self.id, "operation.id")
        require(len(self.outputs) > 0, "operation.outputs", "must not be empty")
        require_unique(tuple(attribute.name for attribute in self.attributes), "operation.attributes")
        for tensor_id in (*self.inputs, *self.outputs):
            validate_identifier(tensor_id, "operation.tensor_id")


@dataclass(frozen=True, slots=True)
class SemanticRegion:
    id: RegionId
    kind: RegionKind
    tensors: tuple[TensorSpec, ...]
    operations: tuple[SemanticOperation, ...]
    inputs: tuple[TensorId, ...]
    outputs: tuple[TensorId, ...]

    def __post_init__(self) -> None:
        require_enum(self.kind, RegionKind, "region.kind")
        validate_identifier(self.id, "region.id")
        require(len(self.tensors) > 0, "region.tensors", "must not be empty")
        require(len(self.operations) > 0, "region.operations", "must not be empty")
        tensor_ids = tuple(tensor.id for tensor in self.tensors)
        require_unique(tensor_ids, "region.tensors")
        require_unique(tuple(operation.id for operation in self.operations), "region.operations")
        known_tensors = set(tensor_ids)
        for tensor_id in (*self.inputs, *self.outputs):
            require(tensor_id in known_tensors, "region.interface", f"unknown tensor {tensor_id!r}")
        for operation in self.operations:
            for tensor_id in (*operation.inputs, *operation.outputs):
                require(tensor_id in known_tensors, "region.operation", f"unknown tensor {tensor_id!r}")
