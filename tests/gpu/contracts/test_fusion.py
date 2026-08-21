"""Tests for the fusion contracts (plan todo 4): roundtrip, decode-rejection,
enum-exhaustiveness, and validation invariants."""

from __future__ import annotations

import pytest

from opop.gpu.contracts import (
    ContractKind,
    ContractValidationError,
    EagerPlanSpec,
    EagerPlanStep,
    FusionMetrics,
    OperationKind,
    RegionKind,
    decode_contract,
    encode_contract,
)
from opop.gpu.contracts.errors import ContractDecodeError, MalformedContractError
from opop.gpu.contracts.ids import OperationId, RegionId, TensorId


def _eager_plan() -> EagerPlanSpec:
    return EagerPlanSpec(
        region_id=RegionId("epilogue.matmul_scale_softmax"),
        steps=(
            EagerPlanStep(OperationId("qk"), OperationKind.MATMUL, TensorId("scores"), True),
            EagerPlanStep(OperationId("scale"), OperationKind.SCALE, TensorId("scaled"), True),
            EagerPlanStep(OperationId("softmax"), OperationKind.SOFTMAX, TensorId("probs"), True),
        ),
        kernel_count=3,
    )


def _fusion_metrics() -> FusionMetrics:
    return FusionMetrics(
        region_id=RegionId("epilogue.matmul_scale_softmax"),
        fused_kernel_count=1,
        eager_kernel_count=3,
        estimated_bytes_moved_removed=1_048_576.0,
    )


def test_region_kind_includes_epilogue_chain() -> None:
    assert RegionKind.EPILOGUE_CHAIN.value == "epilogue_chain"
    assert {kind.value for kind in RegionKind} == {"sdpa", "rwkv7_recurrence", "epilogue_chain"}


def test_contract_kind_includes_fusion_kinds() -> None:
    assert ContractKind.EAGER_PLAN.value == "eager_plan"
    assert ContractKind.FUSION_METRICS.value == "fusion_metrics"


def test_eager_plan_roundtrip() -> None:
    plan = _eager_plan()
    assert decode_contract(encode_contract(plan)) == plan


def test_fusion_metrics_roundtrip() -> None:
    metrics = _fusion_metrics()
    assert decode_contract(encode_contract(metrics)) == metrics


def test_eager_plan_requires_nonempty_steps() -> None:
    with pytest.raises(ContractValidationError):
        EagerPlanSpec(region_id=RegionId("r"), steps=(), kernel_count=1)


def test_eager_plan_kernel_count_must_be_positive() -> None:
    with pytest.raises(ContractValidationError):
        EagerPlanSpec(
            region_id=RegionId("r"),
            steps=(EagerPlanStep(OperationId("o"), OperationKind.SCALE, TensorId("t"), True),),
            kernel_count=0,
        )


def test_fusion_metrics_eager_must_be_at_least_fused() -> None:
    with pytest.raises(ContractValidationError):
        FusionMetrics(
            region_id=RegionId("r"),
            fused_kernel_count=3,
            eager_kernel_count=1,
            estimated_bytes_moved_removed=1.0,
        )


def test_fusion_metrics_bytes_must_be_nonnegative() -> None:
    with pytest.raises(ContractValidationError):
        FusionMetrics(
            region_id=RegionId("r"),
            fused_kernel_count=1,
            eager_kernel_count=3,
            estimated_bytes_moved_removed=-1.0,
        )


def test_decode_rejects_unknown_field() -> None:
    import json

    plan = _eager_plan()
    envelope = json.loads(encode_contract(plan))
    envelope["payload"]["unexpected"] = 1
    with pytest.raises(ContractDecodeError):
        decode_contract(json.dumps(envelope))


def test_decode_rejects_missing_field() -> None:
    import json

    plan = _eager_plan()
    envelope = json.loads(encode_contract(plan))
    del envelope["payload"]["kernel_count"]
    with pytest.raises(MalformedContractError):
        decode_contract(json.dumps(envelope))
