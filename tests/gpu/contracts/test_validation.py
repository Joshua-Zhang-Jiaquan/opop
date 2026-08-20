from __future__ import annotations

import math

import pytest

from opop.gpu.contracts import (
    Backend,
    CandidateId,
    CandidateMode,
    ContentId,
    ContractValidationError,
    DType,
    EnvironmentId,
    KernelCandidate,
    LaunchSpec,
    LayoutSpec,
    Measurement,
    MeasurementId,
    MeasurementStatus,
    MemoryPlan,
    NamedInt,
    RegionId,
    ResourceLimits,
    ResourceUsage,
    ScheduleSpec,
    SuiteId,
    SymbolicDim,
    TensorId,
    TensorRole,
    TensorSpec,
)


def _digest(character: str) -> ContentId:
    return ContentId(f"sha256:{character * 64}")


@pytest.mark.parametrize(
    ("minimum", "maximum", "multiple_of"),
    [(0, 8, 1), (8, 4, 1), (1, 8, 0), (3, 3, 4)],
)
def test_symbolic_dimension_rejects_infeasible_constraints(
    minimum: int,
    maximum: int,
    multiple_of: int,
) -> None:
    # Given a symbolic dimension whose declared range has no valid realization.
    # When the dimension is constructed.
    # Then the typed boundary rejects it immediately.
    with pytest.raises(ContractValidationError, match="symbolic_dim"):
        SymbolicDim("S", minimum, maximum, multiple_of)


def test_layout_rejects_negative_stride() -> None:
    # Given a layout that would walk memory backwards.
    # When it is parsed as a GPU tensor layout.
    # Then negative strides fail closed.
    with pytest.raises(ContractValidationError, match="stride"):
        LayoutSpec(("B", "S"), (16, -1))


def test_tensor_rejects_rank_mismatch() -> None:
    # Given a rank-two shape and rank-three layout.
    layout = LayoutSpec(("B", "S", "D"), (64, 8, 1))

    # When the tensor is constructed.
    # Then shape/layout disagreement is rejected before lowering.
    with pytest.raises(ContractValidationError, match="rank"):
        TensorSpec(TensorId("q"), (1, 8), DType.FP16, layout, TensorRole.INPUT)


def test_candidate_rejects_resource_usage_above_limits() -> None:
    # Given a candidate whose launch requires more shared memory than allowed.
    schedule = ScheduleSpec(Backend.TRITON, (NamedInt("tile", 64),), LaunchSpec((1, 1, 1), (128, 1, 1), 4, 2))

    # When resource estimates are bound to target limits.
    # Then the candidate cannot enter compilation or measurement.
    with pytest.raises(ContractValidationError, match="shared_memory"):
        KernelCandidate(
            CandidateId("candidate.over_limit"),
            RegionId("region.sdpa"),
            89,
            schedule,
            MemoryPlan((), 0),
            ResourceUsage(64, 65_536, 128),
            ResourceLimits(255, 49_152, 1_024),
            CandidateMode.EXECUTE,
            _digest("1"),
            _digest("2"),
        )


@pytest.mark.parametrize(
    ("mode", "source_id", "binary_id"),
    [
        (CandidateMode.EXECUTE, None, _digest("2")),
        (CandidateMode.EXECUTE, _digest("1"), None),
        (CandidateMode.EMIT_ONLY, None, None),
        (CandidateMode.EMIT_ONLY, _digest("1"), _digest("2")),
        (CandidateMode.UNAVAILABLE, _digest("1"), None),
    ],
)
def test_candidate_mode_requires_consistent_artifacts(
    mode: CandidateMode,
    source_id: ContentId | None,
    binary_id: ContentId | None,
) -> None:
    # Given artifact identities inconsistent with the declared candidate mode.
    schedule = ScheduleSpec(Backend.TRITON, (), LaunchSpec((1, 1, 1), (32, 1, 1), 1, 1))

    # When the candidate crosses its typed constructor.
    # Then no misleading executable/emit-only success state can be represented.
    with pytest.raises(ContractValidationError, match="mode"):
        KernelCandidate(
            CandidateId("candidate.mode"),
            RegionId("region.sdpa"),
            89,
            schedule,
            MemoryPlan((), 0),
            ResourceUsage(16, 0, 32),
            ResourceLimits(255, 49_152, 1_024),
            mode,
            source_id,
            binary_id,
        )


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_measurement_rejects_nonfinite_metric(value: float) -> None:
    # Given a measurement carrying a nonfinite reported ratio.
    # When evidence is constructed.
    # Then the value is rejected rather than sanitized or scored.
    with pytest.raises(ContractValidationError, match="finite"):
        Measurement(
            MeasurementId("measurement.nonfinite"),
            CandidateId("candidate.sdpa"),
            SuiteId("suite.sdpa"),
            EnvironmentId("environment.sm89"),
            MeasurementStatus.CANDIDATE_FAILURE,
            (),
            value,
            0.0,
            0,
        )
