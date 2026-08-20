from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum, unique
from math import sqrt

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

from ._common import (
    concrete_shape,
    contiguous_layout,
    require,
    require_dtype,
    tensor_by_id,
)


@unique
class SdpaPhase(StrEnum):
    FORWARD = "forward"
    FORWARD_BACKWARD = "forward_backward"


@dataclass(frozen=True, slots=True)
class SdpaProblem:
    batch: int
    query_length: int
    key_length: int
    query_heads: int
    key_value_heads: int
    head_dim: int
    dtype: DType
    causal: bool
    phase: SdpaPhase

    def __post_init__(self) -> None:
        for name, value in (
            ("batch", self.batch),
            ("query_length", self.query_length),
            ("key_length", self.key_length),
            ("query_heads", self.query_heads),
            ("key_value_heads", self.key_value_heads),
            ("head_dim", self.head_dim),
        ):
            require(type(value) is int and value > 0, name, "must be a positive integer")
        require_dtype(self.dtype)
        require(type(self.causal) is bool, "causal", "must be boolean")
        require(type(self.phase) is SdpaPhase, "phase", "must be an SdpaPhase")
        require(
            self.query_heads % self.key_value_heads == 0,
            "query_heads",
            "must be divisible by key_value_heads for GQA",
        )


def _tensor(
    identifier: str,
    shape: tuple[int, ...],
    axes: tuple[str, ...],
    dtype: DType,
    role: TensorRole,
) -> TensorSpec:
    return TensorSpec(
        TensorId(identifier), shape, dtype, contiguous_layout(axes, shape), role,
    )


def _operation(
    identifier: str,
    kind: OperationKind,
    inputs: tuple[str, ...],
    output: str,
    attributes: tuple[OperationAttribute, ...] = (),
) -> SemanticOperation:
    return SemanticOperation(
        OperationId(identifier),
        kind,
        tuple(TensorId(value) for value in inputs),
        (TensorId(output),),
        attributes,
    )


def lower_sdpa(problem: SdpaProblem) -> SemanticRegion:
    q_shape = (problem.batch, problem.query_length, problem.query_heads, problem.head_dim)
    kv_shape = (problem.batch, problem.key_length, problem.key_value_heads, problem.head_dim)
    score_shape = (problem.batch, problem.query_heads, problem.query_length, problem.key_length)
    tensors = [
        _tensor("q", q_shape, ("B", "Q", "H", "D"), problem.dtype, TensorRole.INPUT),
        _tensor("k", kv_shape, ("B", "K", "G", "D"), problem.dtype, TensorRole.INPUT),
        _tensor("v", kv_shape, ("B", "K", "G", "D"), problem.dtype, TensorRole.INPUT),
        _tensor("scores", score_shape, ("B", "H", "Q", "K"), DType.FP32, TensorRole.INTERMEDIATE),
        _tensor("scaled_scores", score_shape, ("B", "H", "Q", "K"), DType.FP32, TensorRole.INTERMEDIATE),
    ]
    operations = [
        _operation(
            "qk", OperationKind.MATMUL, ("q", "k"), "scores",
            (
                OperationAttribute("transpose_rhs", True),
                OperationAttribute("gqa_group_size", problem.query_heads // problem.key_value_heads),
            ),
        ),
        _operation(
            "scale", OperationKind.SCALE, ("scores",), "scaled_scores",
            (OperationAttribute("factor", 1.0 / sqrt(problem.head_dim)),),
        ),
    ]
    softmax_input = "scaled_scores"
    if problem.causal:
        tensors.append(
            _tensor("masked_scores", score_shape, ("B", "H", "Q", "K"), DType.FP32, TensorRole.INTERMEDIATE),
        )
        operations.append(
            _operation(
                "causal_mask", OperationKind.CAUSAL_MASK, ("scaled_scores",), "masked_scores",
                (OperationAttribute("alignment", "upper_left"),),
            ),
        )
        softmax_input = "masked_scores"
    tensors.extend(
        (
            _tensor("probabilities", score_shape, ("B", "H", "Q", "K"), DType.FP32, TensorRole.INTERMEDIATE),
            _tensor("output", q_shape, ("B", "Q", "H", "D"), problem.dtype, TensorRole.OUTPUT),
        ),
    )
    operations.extend(
        (
            _operation(
                "softmax", OperationKind.SOFTMAX, (softmax_input,), "probabilities",
                (OperationAttribute("axis", "K"), OperationAttribute("accumulation_dtype", "fp32")),
            ),
            _operation(
                "pv", OperationKind.MATMUL, ("probabilities", "v"), "output",
                (
                    OperationAttribute("gqa_group_size", problem.query_heads // problem.key_value_heads),
                    OperationAttribute("phase", problem.phase.value),
                    OperationAttribute("backward_loss", "sum_output_times_dout"),
                ),
            ),
        ),
    )
    inputs = [TensorId("q"), TensorId("k"), TensorId("v")]
    if problem.phase is SdpaPhase.FORWARD_BACKWARD:
        tensors.append(_tensor("dout", q_shape, ("B", "Q", "H", "D"), problem.dtype, TensorRole.INPUT))
        inputs.append(TensorId("dout"))
    suffix = "causal" if problem.causal else "noncausal"
    return SemanticRegion(
        RegionId(f"sdpa.exact.{problem.phase.value}.{suffix}"),
        RegionKind.SDPA,
        tuple(tensors),
        tuple(operations),
        tuple(inputs),
        (TensorId("output"),),
    )


def parse_sdpa(region: SemanticRegion) -> SdpaProblem:
    require(region.kind is RegionKind.SDPA, "region.kind", "expected SDPA")
    q_shape = concrete_shape(tensor_by_id(region.tensors, "q"))
    k_tensor = tensor_by_id(region.tensors, "k")
    k_shape = concrete_shape(k_tensor)
    require(len(q_shape) == 4 and len(k_shape) == 4, "region.shape", "expected rank-four Q and K")
    causal = any(operation.kind is OperationKind.CAUSAL_MASK for operation in region.operations)
    phase = SdpaPhase.FORWARD_BACKWARD if TensorId("dout") in region.inputs else SdpaPhase.FORWARD
    problem = SdpaProblem(
        q_shape[0], q_shape[1], k_shape[1], q_shape[2], k_shape[2], q_shape[3],
        tensor_by_id(region.tensors, "q").dtype, causal, phase,
    )
    require(region == lower_sdpa(problem), "region", "expected canonical exact-SDPA graph")
    return problem
