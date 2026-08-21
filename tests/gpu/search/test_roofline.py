"""Hand-computed tests for the analytical roofline cost model (plan todo 6).

Every expected value is derived by hand from the documented conventions in
``opop.gpu.search.roofline`` (2 FLOPs per MAC, 5 softmax ops per score element,
causal mask factor 0.5, RWKV7 = 9*K*V + 3*K per step-head-batch, fused kernels
move only region inputs/outputs, eager plans write+read each fp32 intermediate).
SM89 peaks: fp32 82.58e12, dense fp16 tensor 165.15e12, bandwidth 1008e9 B/s,
launch overhead 5e-6 s.
"""

from __future__ import annotations

import pytest

from opop.gpu.contracts import DType, OperationKind, TensorId
from opop.gpu.frontends import (
    EpilogueProblem,
    LacesRwkv7Problem,
    SdpaPhase,
    SdpaProblem,
)
from opop.gpu.search import Architecture
from opop.gpu.search.roofline import (
    EVIDENCE_LABEL,
    SM89_SPEC,
    RooflineBound,
    RooflineError,
    epilogue_eager_bytes,
    epilogue_eager_cost,
    epilogue_eager_plan,
    epilogue_flops,
    epilogue_fused_bytes,
    epilogue_fused_cost,
    epilogue_fusion_metrics,
    peak_flops_for,
    roofline_cost,
    rwkv7_eager_bytes,
    rwkv7_eager_cost,
    rwkv7_flops,
    rwkv7_fused_bytes,
    rwkv7_fused_cost,
    sdpa_forward_flops,
    sdpa_fused_bytes,
    sdpa_fused_cost,
    spec_for_architecture,
)


def _sdpa(causal: bool = False, query_heads: int = 1, key_value_heads: int = 1) -> SdpaProblem:
    return SdpaProblem(1, 2, 2, query_heads, key_value_heads, 2, DType.FP16, causal, SdpaPhase.FORWARD)


def _epilogue(causal: bool = False) -> EpilogueProblem:
    return EpilogueProblem(1, 2, 2, 1, 1, 2, DType.FP16, causal)


def _rwkv7(has_initial_state: bool = False) -> LacesRwkv7Problem:
    return LacesRwkv7Problem(1, 2, 1, 2, 2, DType.FP16, has_initial_state)


def test_sdpa_flops_and_bytes_are_hand_computed() -> None:
    problem = _sdpa()
    # score elements = 1*1*2*2 = 4; flops = (4*4*2 + 5*4)*1.0 = 52
    assert sdpa_forward_flops(problem) == 52.0
    # bytes = 2*(2*(1*2*1*2) + 2*(1*2*1*2)) = 2*(8+8) = 32
    assert sdpa_fused_bytes(problem) == 32


def test_sdpa_causal_halves_score_plane_work() -> None:
    assert sdpa_forward_flops(_sdpa(causal=True)) == 26.0
    assert sdpa_fused_bytes(_sdpa(causal=True)) == 32  # mask adds no traffic


def test_sdpa_gqa_scales_heads_correctly() -> None:
    problem = _sdpa(query_heads=4, key_value_heads=2)
    # score elements = 1*4*2*2 = 16; flops = 4*16*2 + 5*16 = 208
    assert sdpa_forward_flops(problem) == 208.0
    # bytes = 2*(2*(1*2*4*2) + 2*(1*2*2*2)) = 2*(32+16) = 96
    assert sdpa_fused_bytes(problem) == 96


def test_sdpa_fused_cost_is_memory_bound_with_launch_overhead() -> None:
    cost = sdpa_fused_cost(_sdpa())
    assert cost.kernel_count == 1
    assert cost.arithmetic_intensity == pytest.approx(52.0 / 32.0)
    assert cost.compute_seconds == pytest.approx(52.0 / 165.15e12)
    assert cost.memory_seconds == pytest.approx(32.0 / 1008e9)
    assert cost.launch_overhead_seconds == pytest.approx(5e-6)
    assert cost.bound is RooflineBound.MEMORY
    assert cost.roofline_seconds == pytest.approx(32.0 / 1008e9 + 5e-6)
    assert cost.evidence_label == EVIDENCE_LABEL


def test_epilogue_flops_and_bytes_are_hand_computed() -> None:
    problem = _epilogue()
    # flops = (2*4*2 + (5+1)*4)*1.0 = 16 + 24 = 40
    assert epilogue_flops(problem) == 40.0
    # fused bytes = 2*(4+4) + fp32 plane 4*4 = 32
    assert epilogue_fused_bytes(problem) == 32
    # eager bytes = 32 + 2 materialized intermediates * 2 * 16 = 96
    assert epilogue_eager_bytes(problem) == 96


def test_epilogue_causal_adds_mask_ops_and_intermediate() -> None:
    problem = _epilogue(causal=True)
    # flops = (16 + (5+1+1)*4)*0.5 = (16+28)/2 = 22
    assert epilogue_flops(problem) == 22.0
    # eager bytes = 32 + 3 intermediates * 2 * 16 = 128
    assert epilogue_eager_bytes(problem) == 128


def test_epilogue_eager_plan_materializes_only_intermediates() -> None:
    plan = epilogue_eager_plan(_epilogue())
    assert plan.kernel_count == 3
    assert [step.operation_id for step in plan.steps] == [
        TensorId("qk"),
        TensorId("scale"),
        TensorId("softmax"),
    ]
    assert [step.materializes_intermediate for step in plan.steps] == [True, True, False]
    assert plan.steps[0].kind is OperationKind.MATMUL
    causal_plan = epilogue_eager_plan(_epilogue(causal=True))
    assert causal_plan.kernel_count == 4
    assert [step.operation_id for step in causal_plan.steps] == [
        TensorId("qk"),
        TensorId("scale"),
        TensorId("causal_mask"),
        TensorId("softmax"),
    ]


def test_epilogue_fusion_metrics_report_removed_traffic() -> None:
    metrics = epilogue_fusion_metrics(_epilogue())
    assert metrics.fused_kernel_count == 1
    assert metrics.eager_kernel_count == 3
    assert metrics.estimated_bytes_moved_removed == 64.0
    causal = epilogue_fusion_metrics(_epilogue(causal=True))
    assert causal.eager_kernel_count == 4
    assert causal.estimated_bytes_moved_removed == 96.0


def test_epilogue_costs_order_eager_above_fused() -> None:
    fused = epilogue_fused_cost(_epilogue())
    eager = epilogue_eager_cost(_epilogue())
    assert fused.kernel_count == 1
    assert eager.kernel_count == 3
    assert eager.bytes_moved == 96
    assert eager.roofline_seconds > fused.roofline_seconds


def test_rwkv7_flops_and_bytes_are_hand_computed() -> None:
    problem = _rwkv7()
    # flops = 1*1*2*(9*2*2 + 3*2) = 2*42 = 84
    assert rwkv7_flops(problem) == 84.0
    # fused bytes = 2*(2*(5*2+2)) + 2*(2*2) + 4*4 = 48 + 8 + 16 = 72
    assert rwkv7_fused_bytes(problem) == 72
    # eager bytes = 2 steps * (2*(10+2) + 2*2 + 2*4*4) = 2*60 = 120
    assert rwkv7_eager_bytes(problem) == 120


def test_rwkv7_initial_state_adds_one_state_read() -> None:
    assert rwkv7_fused_bytes(_rwkv7(has_initial_state=True)) == 88
    assert rwkv7_eager_bytes(_rwkv7(has_initial_state=True)) == 136


def test_rwkv7_eager_cost_counts_per_step_kernels() -> None:
    eager = rwkv7_eager_cost(_rwkv7())
    fused = rwkv7_fused_cost(_rwkv7())
    assert eager.kernel_count == 20
    assert fused.kernel_count == 1
    assert eager.bytes_moved == 120
    assert eager.roofline_seconds > fused.roofline_seconds


def test_roofline_cost_combines_terms_and_selects_bound() -> None:
    memory_bound = roofline_cost(1000.0, 100, 2, DType.FP32, SM89_SPEC)
    assert memory_bound.arithmetic_intensity == pytest.approx(10.0)
    assert memory_bound.compute_seconds == pytest.approx(1000.0 / 82.58e12)
    assert memory_bound.memory_seconds == pytest.approx(100.0 / 1008e9)
    assert memory_bound.launch_overhead_seconds == pytest.approx(1e-5)
    assert memory_bound.bound is RooflineBound.MEMORY
    compute_bound = roofline_cost(1e12, 1, 1, DType.FP32, SM89_SPEC)
    assert compute_bound.bound is RooflineBound.COMPUTE
    assert compute_bound.roofline_seconds == pytest.approx(1e12 / 82.58e12 + 5e-6)


def test_peak_flops_follow_dtype() -> None:
    assert peak_flops_for(SM89_SPEC, DType.FP32) == 82.58e12
    assert peak_flops_for(SM89_SPEC, DType.FP16) == 165.15e12
    assert peak_flops_for(SM89_SPEC, DType.BF16) == 165.15e12


def test_spec_for_architecture_is_sm89_only() -> None:
    assert spec_for_architecture(Architecture.SM89) is SM89_SPEC
    for unsupported in (Architecture.H100, Architecture.H200):
        with pytest.raises(RooflineError):
            spec_for_architecture(unsupported)


@pytest.mark.parametrize(
    "flops,bytes_moved,kernel_count",
    [
        (-1.0, 100, 1),
        (float("inf"), 100, 1),
        (100.0, 0, 1),
        (100.0, 100, 0),
    ],
)
def test_roofline_cost_rejects_invalid_inputs(
    flops: float, bytes_moved: int, kernel_count: int
) -> None:
    with pytest.raises(RooflineError):
        roofline_cost(flops, bytes_moved, kernel_count, DType.FP32, SM89_SPEC)


def test_roofline_estimates_are_deterministic_and_labeled() -> None:
    first = sdpa_fused_cost(_sdpa(causal=True))
    second = sdpa_fused_cost(_sdpa(causal=True))
    assert first == second
    assert first.evidence_label == "analytical_only"
    assert epilogue_fused_cost(_epilogue()).evidence_label == "analytical_only"
    assert rwkv7_fused_cost(_rwkv7()).evidence_label == "analytical_only"
