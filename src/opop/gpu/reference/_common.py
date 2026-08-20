from __future__ import annotations

from dataclasses import dataclass

import torch

from opop.gpu.contracts import DType


@dataclass(frozen=True, slots=True)
class ReferenceValidationError(ValueError):
    path: str
    detail: str

    def __str__(self) -> str:
        return f"invalid reference {self.path}: {self.detail}"


def require(condition: bool, path: str, detail: str) -> None:
    if not condition:
        raise ReferenceValidationError(path, detail)


def torch_dtype(dtype: DType) -> torch.dtype:
    match dtype:
        case DType.FP16:
            return torch.float16
        case DType.BF16:
            return torch.bfloat16
        case DType.FP32:
            return torch.float32


def require_tensor(
    tensor: torch.Tensor,
    path: str,
    shape: tuple[int, ...],
    dtype: torch.dtype,
) -> None:
    require(tensor.device.type == "cpu", path, "CPU tensor required")
    require(tuple(tensor.shape) == shape, path, f"expected shape {shape}")
    require(tensor.dtype is dtype, path, f"expected dtype {dtype}")
    require(tensor.is_contiguous(), path, "contiguous layout required")
