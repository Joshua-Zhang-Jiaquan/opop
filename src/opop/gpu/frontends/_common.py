from __future__ import annotations

from dataclasses import dataclass

from opop.gpu.contracts import DType, LayoutSpec, TensorSpec


@dataclass(frozen=True, slots=True)
class FrontendValidationError(ValueError):
    path: str
    detail: str

    def __str__(self) -> str:
        return f"invalid frontend {self.path}: {self.detail}"


def require(condition: bool, path: str, detail: str) -> None:
    if not condition:
        raise FrontendValidationError(path, detail)


def require_dtype(dtype: DType, path: str = "dtype") -> None:
    require(type(dtype) is DType, path, "expected a supported DType")


def contiguous_layout(axes: tuple[str, ...], shape: tuple[int, ...]) -> LayoutSpec:
    strides: list[int] = []
    stride = 1
    for dimension in reversed(shape):
        strides.append(stride)
        stride *= dimension
    return LayoutSpec(axes, tuple(reversed(strides)))


def tensor_by_id(region_tensors: tuple[TensorSpec, ...], identifier: str) -> TensorSpec:
    matches = tuple(tensor for tensor in region_tensors if tensor.id == identifier)
    require(len(matches) == 1, f"tensors.{identifier}", "expected exactly one tensor")
    return matches[0]


def concrete_shape(tensor: TensorSpec) -> tuple[int, ...]:
    require(
        all(type(dimension) is int for dimension in tensor.shape),
        f"tensors.{tensor.id}.shape",
        "frontend regions require concrete dimensions",
    )
    return tuple(dimension for dimension in tensor.shape if type(dimension) is int)
