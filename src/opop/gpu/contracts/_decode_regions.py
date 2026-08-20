from __future__ import annotations

from typing import assert_never

from ._decode import JsonValue, Reader, _malformed, attribute_value, integer_value, string_value
from .enums import DType, OperationKind, RegionKind, TensorRole
from .ids import OperationId, RegionId, TensorId
from .regions import OperationAttribute, SemanticOperation, SemanticRegion
from .tensors import Dimension, LayoutSpec, SymbolicDim, TensorSpec


def _symbolic_dim(value: JsonValue, path: str) -> SymbolicDim:
    reader = Reader.exact(value, path, ("name", "minimum", "maximum", "multiple_of"))
    maximum_value = reader.value("maximum")
    match maximum_value:
        case None:
            maximum = None
        case bool():
            _malformed(f"expected integer or null at {path}.maximum")
        case int():
            maximum = maximum_value
        case unreachable:
            _malformed(f"expected integer or null at {path}.maximum")
            assert_never(unreachable)
    return SymbolicDim(reader.string("name"), reader.integer("minimum"), maximum, reader.integer("multiple_of"))


def _dimension(value: JsonValue, path: str) -> Dimension:
    match value:
        case bool():
            return integer_value(value, path)
        case int():
            return value
        case dict():
            return _symbolic_dim(value, path)
        case unreachable:
            _malformed(f"expected integer or object at {path}")
            assert_never(unreachable)


def _layout(value: JsonValue, path: str) -> LayoutSpec:
    reader = Reader.exact(value, path, ("axes", "strides"))
    axes = tuple(string_value(item, f"{path}.axes[{index}]") for index, item in enumerate(reader.array("axes")))
    strides = tuple(integer_value(item, f"{path}.strides[{index}]") for index, item in enumerate(reader.array("strides")))
    return LayoutSpec(axes, strides)


def _tensor(value: JsonValue, path: str) -> TensorSpec:
    reader = Reader.exact(value, path, ("id", "shape", "dtype", "layout", "role"))
    shape = tuple(_dimension(item, f"{path}.shape[{index}]") for index, item in enumerate(reader.array("shape")))
    return TensorSpec(
        TensorId(reader.string("id")),
        shape,
        reader.enum("dtype", DType),
        _layout(reader.value("layout"), f"{path}.layout"),
        reader.enum("role", TensorRole),
    )


def _attribute(value: JsonValue, path: str) -> OperationAttribute:
    reader = Reader.exact(value, path, ("name", "value"))
    return OperationAttribute(reader.string("name"), attribute_value(reader.value("value"), f"{path}.value"))


def _operation(value: JsonValue, path: str) -> SemanticOperation:
    reader = Reader.exact(value, path, ("id", "kind", "inputs", "outputs", "attributes"))
    inputs = tuple(TensorId(string_value(item, f"{path}.inputs[{index}]")) for index, item in enumerate(reader.array("inputs")))
    outputs = tuple(TensorId(string_value(item, f"{path}.outputs[{index}]")) for index, item in enumerate(reader.array("outputs")))
    attributes = tuple(_attribute(item, f"{path}.attributes[{index}]") for index, item in enumerate(reader.array("attributes")))
    return SemanticOperation(OperationId(reader.string("id")), reader.enum("kind", OperationKind), inputs, outputs, attributes)


def decode_region(value: JsonValue) -> SemanticRegion:
    reader = Reader.exact(value, "$.payload", ("id", "kind", "tensors", "operations", "inputs", "outputs"))
    tensors = tuple(_tensor(item, f"$.payload.tensors[{index}]") for index, item in enumerate(reader.array("tensors")))
    operations = tuple(_operation(item, f"$.payload.operations[{index}]") for index, item in enumerate(reader.array("operations")))
    inputs = tuple(TensorId(string_value(item, f"$.payload.inputs[{index}]")) for index, item in enumerate(reader.array("inputs")))
    outputs = tuple(TensorId(string_value(item, f"$.payload.outputs[{index}]")) for index, item in enumerate(reader.array("outputs")))
    return SemanticRegion(RegionId(reader.string("id")), reader.enum("kind", RegionKind), tensors, operations, inputs, outputs)
