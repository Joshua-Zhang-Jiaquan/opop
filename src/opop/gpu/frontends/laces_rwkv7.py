from __future__ import annotations

from dataclasses import dataclass

from opop.gpu.contracts import (
    DType,
    OperationAttribute,
    OperationId,
    OperationKind,
    RegionId,
    RegionKind,
    SemanticOperation,
    SemanticRegion,
    TensorId,
    TensorRole,
    TensorSpec,
)

from ._common import concrete_shape, contiguous_layout, require, require_dtype, tensor_by_id


@dataclass(frozen=True, slots=True)
class LacesRwkv7Problem:
    batch: int
    sequence: int
    heads: int
    key_dim: int
    value_dim: int
    dtype: DType
    has_initial_state: bool

    def __post_init__(self) -> None:
        for name, value in (
            ("batch", self.batch),
            ("sequence", self.sequence),
            ("heads", self.heads),
            ("key_dim", self.key_dim),
            ("value_dim", self.value_dim),
        ):
            require(type(value) is int and value > 0, name, "must be a positive integer")
        require_dtype(self.dtype)
        require(type(self.has_initial_state) is bool, "has_initial_state", "must be boolean")


def _tensor(
    identifier: str,
    shape: tuple[int, ...],
    axes: tuple[str, ...],
    dtype: DType,
    role: TensorRole,
) -> TensorSpec:
    return TensorSpec(TensorId(identifier), shape, dtype, contiguous_layout(axes, shape), role)


def lower_laces_rwkv7(problem: LacesRwkv7Problem) -> SemanticRegion:
    key_shape = (problem.batch, problem.sequence, problem.heads, problem.key_dim)
    value_shape = (problem.batch, problem.sequence, problem.heads, problem.value_dim)
    state_shape = (problem.batch, problem.heads, problem.key_dim, problem.value_dim)
    tensors = [
        _tensor(name, key_shape, ("B", "T", "H", "K"), problem.dtype, TensorRole.INPUT)
        for name in ("r", "w", "k")
    ]
    tensors.append(_tensor("v", value_shape, ("B", "T", "H", "V"), problem.dtype, TensorRole.INPUT))
    tensors.extend(
        _tensor(name, key_shape, ("B", "T", "H", "K"), problem.dtype, TensorRole.INPUT)
        for name in ("kk", "a")
    )
    inputs = [TensorId(name) for name in ("r", "w", "k", "v", "kk", "a")]
    if problem.has_initial_state:
        tensors.append(
            _tensor("initial_state", state_shape, ("B", "H", "K", "V"), DType.FP32, TensorRole.STATE),
        )
        inputs.append(TensorId("initial_state"))
    tensors.extend(
        (
            _tensor("pre_norm_y", value_shape, ("B", "T", "H", "V"), problem.dtype, TensorRole.OUTPUT),
            _tensor("final_state", state_shape, ("B", "H", "K", "V"), DType.FP32, TensorRole.STATE),
        ),
    )
    operation = SemanticOperation(
        OperationId("rwkv7.recurrence"),
        OperationKind.RECURRENCE,
        tuple(inputs),
        (TensorId("pre_norm_y"), TensorId("final_state")),
        (
            OperationAttribute("contract", "laces.todo3.v1"),
            OperationAttribute("scope", "recurrence_core_only"),
            OperationAttribute("state_accumulation_dtype", "fp32"),
            OperationAttribute("output_dtype", "v.dtype"),
            OperationAttribute("has_initial_state", problem.has_initial_state),
            OperationAttribute("return_final_state", True),
        ),
    )
    state_suffix = "state" if problem.has_initial_state else "zero_state"
    return SemanticRegion(
        RegionId(f"laces.rwkv7.recurrence_core.{state_suffix}"),
        RegionKind.RWKV7_RECURRENCE,
        tuple(tensors),
        (operation,),
        tuple(inputs),
        (TensorId("pre_norm_y"), TensorId("final_state")),
    )


def parse_laces_rwkv7(region: SemanticRegion) -> LacesRwkv7Problem:
    require(region.kind is RegionKind.RWKV7_RECURRENCE, "region.kind", "expected RWKV7 recurrence")
    r_tensor = tensor_by_id(region.tensors, "r")
    v_tensor = tensor_by_id(region.tensors, "v")
    r_shape = concrete_shape(r_tensor)
    v_shape = concrete_shape(v_tensor)
    require(len(r_shape) == 4 and len(v_shape) == 4, "region.shape", "expected rank-four streams")
    problem = LacesRwkv7Problem(
        r_shape[0], r_shape[1], r_shape[2], r_shape[3], v_shape[3], r_tensor.dtype,
        TensorId("initial_state") in region.inputs,
    )
    require(region == lower_laces_rwkv7(problem), "region", "expected canonical LACES RWKV7 graph")
    return problem
