from __future__ import annotations

import pytest

from opop.gpu.contracts import (
    CandidateId,
    DType,
    LayoutSpec,
    OperationAttribute,
    OperationId,
    OperationKind,
    RegionId,
    RegionKind,
    SemanticOperation,
    SemanticRegion,
    SymbolicDim,
    TensorId,
    TensorRole,
    TensorSpec,
)


@pytest.fixture
def sdpa_region() -> SemanticRegion:
    batch = SymbolicDim(name="B", minimum=1, maximum=8)
    heads = SymbolicDim(name="H", minimum=1, maximum=32)
    sequence = SymbolicDim(name="S", minimum=1, maximum=4096, multiple_of=8)
    head_dim = SymbolicDim(name="D", minimum=16, maximum=256, multiple_of=8)
    qkv_layout = LayoutSpec(
        axes=("B", "S", "H", "D"),
        strides=(131_072, 2_048, 128, 1),
    )
    score_layout = LayoutSpec(
        axes=("B", "H", "Q", "K"),
        strides=(262_144, 16_384, 128, 1),
    )
    tensors = (
        TensorSpec(TensorId("q"), (batch, sequence, heads, head_dim), DType.FP16, qkv_layout, TensorRole.INPUT),
        TensorSpec(TensorId("k"), (batch, sequence, heads, head_dim), DType.FP16, qkv_layout, TensorRole.INPUT),
        TensorSpec(TensorId("v"), (batch, sequence, heads, head_dim), DType.FP16, qkv_layout, TensorRole.INPUT),
        TensorSpec(TensorId("scores"), (batch, heads, sequence, sequence), DType.FP32, score_layout, TensorRole.INTERMEDIATE),
        TensorSpec(TensorId("probabilities"), (batch, heads, sequence, sequence), DType.FP32, score_layout, TensorRole.INTERMEDIATE),
        TensorSpec(TensorId("output"), (batch, sequence, heads, head_dim), DType.FP16, qkv_layout, TensorRole.OUTPUT),
    )
    operations = (
        SemanticOperation(
            id=OperationId("qk"),
            kind=OperationKind.MATMUL,
            inputs=(TensorId("q"), TensorId("k")),
            outputs=(TensorId("scores"),),
            attributes=(OperationAttribute("transpose_rhs", True),),
        ),
        SemanticOperation(
            id=OperationId("mask"),
            kind=OperationKind.CAUSAL_MASK,
            inputs=(TensorId("scores"),),
            outputs=(TensorId("scores"),),
            attributes=(OperationAttribute("causal", True),),
        ),
        SemanticOperation(
            id=OperationId("softmax"),
            kind=OperationKind.SOFTMAX,
            inputs=(TensorId("scores"),),
            outputs=(TensorId("probabilities"),),
            attributes=(OperationAttribute("axis", "K"),),
        ),
        SemanticOperation(
            id=OperationId("pv"),
            kind=OperationKind.MATMUL,
            inputs=(TensorId("probabilities"), TensorId("v")),
            outputs=(TensorId("output"),),
        ),
    )
    return SemanticRegion(
        id=RegionId("sdpa.forward"),
        kind=RegionKind.SDPA,
        tensors=tensors,
        operations=operations,
        inputs=(TensorId("q"), TensorId("k"), TensorId("v")),
        outputs=(TensorId("output"),),
    )


@pytest.fixture
def rwkv_region() -> SemanticRegion:
    batch = SymbolicDim(name="B", minimum=1, maximum=8)
    time = SymbolicDim(name="T", minimum=1, maximum=4096)
    heads = SymbolicDim(name="H", minimum=1, maximum=64)
    key = SymbolicDim(name="K", minimum=16, maximum=128, multiple_of=8)
    stream_layout = LayoutSpec(axes=("B", "T", "H", "K"), strides=(262_144, 4_096, 64, 1))
    state_layout = LayoutSpec(axes=("B", "H", "K0", "K1"), strides=(262_144, 4_096, 64, 1))
    stream_shape = (batch, time, heads, key)
    tensors = tuple(
        TensorSpec(TensorId(name), stream_shape, DType.BF16, stream_layout, TensorRole.INPUT)
        for name in ("r", "w", "k", "v", "kk", "a")
    ) + (
        TensorSpec(TensorId("initial_state"), (batch, heads, key, key), DType.FP32, state_layout, TensorRole.STATE),
        TensorSpec(TensorId("pre_norm_y"), stream_shape, DType.FP32, stream_layout, TensorRole.OUTPUT),
        TensorSpec(TensorId("final_state"), (batch, heads, key, key), DType.FP32, state_layout, TensorRole.STATE),
    )
    operation = SemanticOperation(
        id=OperationId("rwkv7.recurrence"),
        kind=OperationKind.RECURRENCE,
        inputs=tuple(TensorId(name) for name in ("r", "w", "k", "v", "kk", "a", "initial_state")),
        outputs=(TensorId("pre_norm_y"), TensorId("final_state")),
        attributes=(OperationAttribute("state_accumulation_dtype", "fp32"),),
    )
    return SemanticRegion(
        id=RegionId("rwkv7.recurrence_core"),
        kind=RegionKind.RWKV7_RECURRENCE,
        tensors=tensors,
        operations=(operation,),
        inputs=tuple(TensorId(name) for name in ("r", "w", "k", "v", "kk", "a", "initial_state")),
        outputs=(TensorId("pre_norm_y"), TensorId("final_state")),
    )


@pytest.fixture
def candidate_id() -> CandidateId:
    return CandidateId("candidate.sdpa.vector")
