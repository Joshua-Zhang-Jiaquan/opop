"""Epilogue-chain frontend for the kernel-fusion research direction (plan todo 5).

An *epilogue chain* is the attention-score subgraph that precedes the final
``pv`` matmul: ``qk-matmul -> scale -> [causal-mask] -> softmax``. It is the
canonical multi-op region that a fused kernel collapses into a single kernel
(keeping the intermediate ``scores``/``scaled_scores``/``probabilities`` tensors
in registers/shared memory instead of materializing them to global memory).

This frontend lowers an :class:`EpilogueProblem` to a canonical
:class:`~opop.gpu.contracts.SemanticRegion` of kind
:attr:`opop.gpu.contracts.RegionKind.EPILOGUE_CHAIN`, and parses it back
(:func:`parse_epilogue`) for the verification ``static.semantics`` check.
"""

from __future__ import annotations

from dataclasses import dataclass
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

__all__ = ["EpilogueProblem", "lower_epilogue", "parse_epilogue"]


@dataclass(frozen=True, slots=True)
class EpilogueProblem:
    """An attention-epilogue chain (qk-matmul -> scale -> [mask] -> softmax).

    Attributes:
        batch: Batch size.
        query_length: Query sequence length.
        key_length: Key sequence length.
        query_heads: Number of query heads.
        key_value_heads: Number of key/value heads (GQA; divides query_heads).
        head_dim: Per-head dimension.
        dtype: Input/output element dtype.
        causal: Whether a causal mask is applied before the softmax.
    """

    batch: int
    query_length: int
    key_length: int
    query_heads: int
    key_value_heads: int
    head_dim: int
    dtype: DType
    causal: bool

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


def lower_epilogue(problem: EpilogueProblem) -> SemanticRegion:
    """Lower ``problem`` to a canonical EPILOGUE_CHAIN semantic region."""
    q_shape = (problem.batch, problem.query_length, problem.query_heads, problem.head_dim)
    kv_shape = (problem.batch, problem.key_length, problem.key_value_heads, problem.head_dim)
    score_shape = (problem.batch, problem.query_heads, problem.query_length, problem.key_length)
    group_size = problem.query_heads // problem.key_value_heads
    tensors = [
        _tensor("q", q_shape, ("B", "Q", "H", "D"), problem.dtype, TensorRole.INPUT),
        _tensor("k", kv_shape, ("B", "K", "G", "D"), problem.dtype, TensorRole.INPUT),
        _tensor("scores", score_shape, ("B", "H", "Q", "K"), DType.FP32, TensorRole.INTERMEDIATE),
        _tensor("scaled_scores", score_shape, ("B", "H", "Q", "K"), DType.FP32, TensorRole.INTERMEDIATE),
    ]
    operations = [
        _operation(
            "qk", OperationKind.MATMUL, ("q", "k"), "scores",
            (
                OperationAttribute("transpose_rhs", True),
                OperationAttribute("gqa_group_size", group_size),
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
    tensors.append(
        _tensor("probabilities", score_shape, ("B", "H", "Q", "K"), DType.FP32, TensorRole.OUTPUT),
    )
    operations.append(
        _operation(
            "softmax", OperationKind.SOFTMAX, (softmax_input,), "probabilities",
            (OperationAttribute("axis", "K"), OperationAttribute("accumulation_dtype", "fp32")),
        ),
    )
    suffix = "causal" if problem.causal else "noncausal"
    return SemanticRegion(
        RegionId(f"epilogue.matmul_scale_softmax.{suffix}"),
        RegionKind.EPILOGUE_CHAIN,
        tuple(tensors),
        tuple(operations),
        (TensorId("q"), TensorId("k")),
        (TensorId("probabilities"),),
    )


def parse_epilogue(region: SemanticRegion) -> EpilogueProblem:
    """Parse a canonical EPILOGUE_CHAIN region back into an :class:`EpilogueProblem`.

    Raises:
        FrontendValidationError: If the region is not a canonical epilogue chain.
    """
    require(region.kind is RegionKind.EPILOGUE_CHAIN, "region.kind", "expected EPILOGUE_CHAIN")
    q_shape = concrete_shape(tensor_by_id(region.tensors, "q"))
    k_shape = concrete_shape(tensor_by_id(region.tensors, "k"))
    require(len(q_shape) == 4 and len(k_shape) == 4, "region.shape", "expected rank-four Q and K")
    causal = any(operation.kind is OperationKind.CAUSAL_MASK for operation in region.operations)
    problem = EpilogueProblem(
        q_shape[0], q_shape[1], k_shape[1], q_shape[2], k_shape[2], q_shape[3],
        tensor_by_id(region.tensors, "q").dtype, causal,
    )
    require(region == lower_epilogue(problem), "region", "expected canonical epilogue chain")
    return problem
