from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final, TypeAlias, assert_never

from ._validation import require, require_enum, require_unique
from .enums import DType, TensorRole
from .ids import TensorId, validate_identifier

_AXIS: Final = re.compile(r"^[A-Z][A-Z0-9_]{0,15}$")


@dataclass(frozen=True, slots=True)
class SymbolicDim:
    name: str
    minimum: int = 1
    maximum: int | None = None
    multiple_of: int = 1

    def __post_init__(self) -> None:
        require(_AXIS.fullmatch(self.name) is not None, "symbolic_dim.name", "invalid axis name")
        require(self.minimum >= 1, "symbolic_dim.minimum", "must be positive")
        require(self.multiple_of >= 1, "symbolic_dim.multiple_of", "must be positive")
        if self.maximum is not None:
            require(self.maximum >= self.minimum, "symbolic_dim.maximum", "must not be below minimum")
            first_valid = ((self.minimum + self.multiple_of - 1) // self.multiple_of) * self.multiple_of
            require(first_valid <= self.maximum, "symbolic_dim.constraints", "range has no valid multiple")


Dimension: TypeAlias = int | SymbolicDim


@dataclass(frozen=True, slots=True)
class LayoutSpec:
    axes: tuple[str, ...]
    strides: tuple[int, ...]

    def __post_init__(self) -> None:
        require(len(self.axes) > 0, "layout.axes", "must not be empty")
        require(len(self.axes) == len(self.strides), "layout.rank", "axes and strides differ")
        require_unique(self.axes, "layout.axes")
        for axis in self.axes:
            require(_AXIS.fullmatch(axis) is not None, "layout.axes", f"invalid axis {axis!r}")
        for stride in self.strides:
            require(stride >= 0, "layout.stride", "negative stride is unsupported")


@dataclass(frozen=True, slots=True)
class TensorSpec:
    id: TensorId
    shape: tuple[Dimension, ...]
    dtype: DType
    layout: LayoutSpec
    role: TensorRole

    def __post_init__(self) -> None:
        require_enum(self.dtype, DType, "tensor.dtype")
        require_enum(self.role, TensorRole, "tensor.role")
        validate_identifier(self.id, "tensor.id")
        require(len(self.shape) == len(self.layout.axes), "tensor.rank", "shape and layout differ")
        for dimension in self.shape:
            match dimension:
                case bool():
                    require(False, "tensor.shape", "boolean is not a dimension")
                case int():
                    require(dimension >= 1, "tensor.shape", "concrete dimensions must be positive")
                case SymbolicDim():
                    continue
                case unreachable:
                    assert_never(unreachable)
