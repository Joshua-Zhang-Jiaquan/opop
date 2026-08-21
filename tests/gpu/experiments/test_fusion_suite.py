"""Tests for the fusion suite + eager plans (plan todo 15): eager plan
structure, hand-computed byte models, case grid, split audit, and sealing."""

from __future__ import annotations

from dataclasses import replace

import pytest

from opop.gpu.contracts import DType, OperationKind
from opop.gpu.experiments import fusion_suite
from opop.gpu.experiments.fusion_suite import FusionCase, FusionSuiteError
from opop.gpu.frontends import EpilogueProblem, LacesRwkv7Problem, SdpaPhase, SdpaProblem
from opop.gpu.search.roofline import epilogue_eager_plan, rwkv7_fused_bytes, sdpa_fused_bytes


def _sdpa(causal: bool = False) -> SdpaProblem:
    return SdpaProblem(1, 256, 256, 16, 4, 64, DType.FP16, causal, SdpaPhase.FORWARD)


def _epilogue(causal: bool = False) -> EpilogueProblem:
    return EpilogueProblem(1, 256, 256, 16, 4, 64, DType.FP16, causal)


def _rwkv7(sequence: int = 16) -> LacesRwkv7Problem:
    return LacesRwkv7Problem(1, sequence, 2, 16, 16, DType.FP16, False)


def test_sdpa_eager_plan_structure() -> None:
    plan = fusion_suite.sdpa_eager_plan(_sdpa(causal=False))
    assert [str(step.operation_id) for step in plan.steps] == ["qk", "scale", "softmax", "pv"]
    assert [step.materializes_intermediate for step in plan.steps] == [True, True, True, False]
    assert plan.kernel_count == 4
    causal_plan = fusion_suite.sdpa_eager_plan(_sdpa(causal=True))
    assert [str(step.operation_id) for step in causal_plan.steps] == [
        "qk", "scale", "causal_mask", "softmax", "pv",
    ]
    assert causal_plan.kernel_count == 5
    assert causal_plan.steps[0].kind is OperationKind.MATMUL
    assert causal_plan.steps[-1].kind is OperationKind.MATMUL


def test_rwkv7_eager_plan_is_ten_kernels_per_step() -> None:
    plan = fusion_suite.rwkv7_eager_plan(_rwkv7(sequence=16))
    assert plan.kernel_count == 10 * 16
    assert len(plan.steps) == 160
    assert len({str(step.operation_id) for step in plan.steps}) == 160
    out_sums = [step for step in plan.steps if str(step.operation_id).endswith(".out_sum")]
    assert len(out_sums) == 16
    assert all(not step.materializes_intermediate for step in out_sums)
    assert all(step.materializes_intermediate for step in plan.steps if step not in out_sums)


def test_epilogue_chain_reuses_the_roofline_eager_plan() -> None:
    case = FusionCase("c", fusion_suite.CHAIN_EPILOGUE, "tuning", _epilogue(causal=True))
    assert fusion_suite.eager_plan_for(case) == epilogue_eager_plan(_epilogue(causal=True))


def test_sdpa_eager_bytes_are_hand_computable() -> None:
    problem = _sdpa(causal=False)
    score_plane = 1 * 16 * 256 * 256
    expected = sdpa_fused_bytes(problem) + 2 * 4 * score_plane * 3
    assert fusion_suite.sdpa_eager_bytes(problem) == expected
    causal = _sdpa(causal=True)
    assert fusion_suite.sdpa_eager_bytes(causal) == sdpa_fused_bytes(causal) + 2 * 4 * score_plane * 4


def test_rwkv7_eager_bytes_are_hand_computable() -> None:
    problem = _rwkv7(sequence=16)
    state = 1 * 2 * 16 * 16
    expected = rwkv7_fused_bytes(problem) + 2 * 4 * state * 16
    assert fusion_suite.rwkv7_eager_bytes(problem) == expected


def test_fusion_cases_form_the_split_grid() -> None:
    cases = fusion_suite.fusion_cases()
    assert len(cases) == 20
    assert [case.case_id for case in cases] == [
        f"fusion-suite-v1-{index:03d}" for index in range(20)
    ]
    tuning = [case for case in cases if case.split == "tuning"]
    held_out = [case for case in cases if case.split == "held_out"]
    assert (len(tuning), len(held_out)) == (10, 10)
    chains = {case.chain for case in cases}
    assert chains == {
        fusion_suite.CHAIN_SDPA_FLAGSHIP,
        fusion_suite.CHAIN_EPILOGUE,
        fusion_suite.CHAIN_RWKV7_CORE,
    }
    assert sum(1 for case in cases if case.chain == fusion_suite.CHAIN_SDPA_FLAGSHIP) == 8
    assert sum(1 for case in cases if case.chain == fusion_suite.CHAIN_EPILOGUE) == 8
    assert sum(1 for case in cases if case.chain == fusion_suite.CHAIN_RWKV7_CORE) == 4


def test_fusion_metrics_report_one_fused_vs_many_eager_kernels() -> None:
    for case in fusion_suite.fusion_cases():
        metrics = fusion_suite.fusion_metrics_for(case)
        plan = fusion_suite.eager_plan_for(case)
        assert metrics.fused_kernel_count == 1
        assert metrics.eager_kernel_count == plan.kernel_count
        assert metrics.estimated_bytes_moved_removed == pytest.approx(
            fusion_suite.eager_bytes_for(case) - fusion_suite.fused_bytes_for(case)
        )
        assert metrics.estimated_bytes_moved_removed > 0


def test_chain_and_problem_type_mismatch_is_rejected() -> None:
    mismatched = FusionCase("c", fusion_suite.CHAIN_RWKV7_CORE, "tuning", _sdpa())
    with pytest.raises(FusionSuiteError, match="does not match"):
        fusion_suite.eager_plan_for(mismatched)
    with pytest.raises(FusionSuiteError, match="does not match"):
        fusion_suite.fused_bytes_for(mismatched)
    with pytest.raises(FusionSuiteError, match="does not match"):
        fusion_suite.eager_bytes_for(mismatched)


def test_manifest_seal_is_deterministic_and_drift_sensitive() -> None:
    manifest = fusion_suite.fusion_suite_manifest()
    assert manifest.suite_id == "fusion-suite-v1"
    assert (manifest.tuning_case_count, manifest.held_out_case_count) == (10, 10)
    first = fusion_suite.fusion_suite_sealed_hash(manifest)
    assert first == fusion_suite.fusion_suite_sealed_hash(fusion_suite.fusion_suite_manifest())
    drifted = replace(manifest, held_out_case_count=9)
    assert fusion_suite.fusion_suite_sealed_hash(drifted) != first


def test_split_audit_passes_on_the_canonical_manifest() -> None:
    manifest = fusion_suite.fusion_suite_manifest()
    audit = dict(fusion_suite.audit_fusion_split_leakage(manifest))
    assert audit == {
        "sdpa_shape_census_disjoint": True,
        "rwkv7_sequence_census_disjoint": True,
        "case_counts_coherent": True,
        "case_ids_unique": True,
    }


def test_split_audit_fails_closed_on_leaked_shapes() -> None:
    manifest = fusion_suite.fusion_suite_manifest()
    leaked_cases = list(manifest.cases)
    tuning_case = dict(leaked_cases[0])
    raw_axes = tuning_case["axes"]
    assert isinstance(raw_axes, dict)
    axes = dict(raw_axes)
    axes["seqlen"] = 512
    tuning_case["axes"] = axes
    leaked_cases[0] = tuning_case
    leaked = replace(manifest, cases=tuple(leaked_cases))
    audit = dict(fusion_suite.audit_fusion_split_leakage(leaked))
    assert audit["sdpa_shape_census_disjoint"] is False
