from __future__ import annotations

import math
from typing import Literal, TypeAlias, assert_never

import pytest

from opop.gpu.search.domain import (
    ALLOWED_SEEDS,
    Architecture,
    AttemptIdentity,
    AttemptOutcome,
    BackendId,
    CandidateParameters,
    EvaluationFailure,
    Fidelity,
    GpuSearchError,
    ModelMethodId,
    OperationFamily,
    SearchBudget,
    SearchSuite,
    TimingAdmission,
    TimingAdmissionId,
    VerificationReportId,
)
from opop.gpu.search.promotion import PromotionState


def _identity() -> AttemptIdentity:
    return AttemptIdentity(
        ModelMethodId("method-a"),
        ALLOWED_SEEDS[0],
        OperationFamily.FUSION,
        Architecture.H100,
        SearchSuite.TUNING,
        "candidate-a",
        BackendId("cuda"),
    )


def _outcome(
    stage: Fidelity,
    *,
    failure: EvaluationFailure | None = None,
    compile_seconds: float = 1.0,
    kernel_seconds: float = 1.0,
    measurement_seconds: float = 1.0,
    gpu_seconds: float = 1.0,
    report: VerificationReportId | None = None,
    admission: TimingAdmission | None = None,
) -> AttemptOutcome:
    if stage is Fidelity.STATIC:
        compile_seconds, kernel_seconds, measurement_seconds = 0.0, 0.0, 0.0
    elif stage is Fidelity.COMPILE:
        kernel_seconds, measurement_seconds = 0.0, 0.0
    elif stage is Fidelity.MICRO:
        measurement_seconds = 0.0
    return AttemptOutcome(
        _identity(),
        CandidateParameters("candidate-a", 1, 1, 1),
        stage,
        1_000,
        900,
        compile_seconds,
        kernel_seconds,
        measurement_seconds,
        gpu_seconds,
        report,
        admission,
        failure,
    )


ElapsedMetric: TypeAlias = Literal["compile", "kernel", "measurement"]


def _with_elapsed(stage: Fidelity, field: ElapsedMetric, seconds: float) -> AttemptOutcome:
    match field:
        case "compile":
            return AttemptOutcome(_identity(), CandidateParameters("candidate-a", 1, 1, 1), stage, 1_000, 900, seconds, 0.0, 0.0, 1.0, None, None, None)
        case "kernel":
            return AttemptOutcome(_identity(), CandidateParameters("candidate-a", 1, 1, 1), stage, 1_000, 900, 0.0, seconds, 0.0, 1.0, None, None, None)
        case "measurement":
            return AttemptOutcome(_identity(), CandidateParameters("candidate-a", 1, 1, 1), stage, 1_000, 900, 0.0, 0.0, seconds, 1.0, None, None, None)
        case unreachable:
            assert_never(unreachable)


@pytest.mark.parametrize(
    ("stage", "field", "limit", "failure"),
    [
        (Fidelity.COMPILE, "compile", 120.0, EvaluationFailure.COMPILE),
        (Fidelity.MICRO, "kernel", 10.0, EvaluationFailure.KERNEL_TIMEOUT),
        (Fidelity.REPRESENTATIVE, "measurement", 180.0, EvaluationFailure.MEASUREMENT_TIMEOUT),
        (Fidelity.FULL_TUNING, "measurement", 180.0, EvaluationFailure.MEASUREMENT_TIMEOUT),
    ],
)
def test_timeout_at_exact_limit_passes_and_excess_fails(
    stage: Fidelity, field: ElapsedMetric, limit: float, failure: EvaluationFailure
) -> None:
    # Given a stage duration at and just beyond its exact timeout.
    # When outcomes are constructed.
    exact = _with_elapsed(stage, field, limit)
    excess = _with_elapsed(stage, field, limit + 0.001)

    # Then only the excess reports the stage-specific timeout.
    assert exact.failure is None
    assert excess.failure is failure


def test_static_rejects_irrelevant_compile_duration_instead_of_classifying_it() -> None:
    # Given a static attempt that carries a compile-only metric.
    # When the typed outcome crosses its boundary.
    # Then it is invalid, never silently reclassified as a compile failure.
    with pytest.raises(GpuSearchError, match="static"):
        AttemptOutcome(_identity(), CandidateParameters("candidate-a", 1, 1, 1), Fidelity.STATIC, 1_000, 900, 121.0, 0.0, 0.0, 1.0, None, None, None)


def test_vram_requires_ninety_percent_of_initial_free_memory() -> None:
    # Given actual candidate memory at the boundary and beyond it.
    accepted = _outcome(Fidelity.STATIC, gpu_seconds=0.0)
    rejected = _outcome(Fidelity.STATIC, gpu_seconds=0.0, failure=None)

    # When the static outcomes are built with the memory boundary.
    assert accepted.candidate_actual_vram_bytes == 900
    with pytest.raises(GpuSearchError, match="VRAM"):
        AttemptOutcome(
            _identity(), CandidateParameters("candidate-a", 1, 1, 1), Fidelity.STATIC,
            1_000, 901, 0.0, 0.0, 0.0, 0.0, None, None, None,
        )
    assert rejected.failure is None


def test_promotion_requires_contiguous_verified_reports_before_timing() -> None:
    # Given a fresh promotion state and successful static/compile results.
    state = PromotionState()
    state = state.accept(_outcome(Fidelity.STATIC, gpu_seconds=0.0))
    state = state.accept(_outcome(Fidelity.COMPILE, gpu_seconds=0.0))

    # When timing skips the verification identities.
    # Then the state machine rejects the transition.
    with pytest.raises(GpuSearchError, match="verification"):
        state.accept(_outcome(Fidelity.MICRO))


def test_promotion_stops_on_failure() -> None:
    # Given a verification failure at the next contiguous stage.
    state = PromotionState().accept(_outcome(Fidelity.STATIC, gpu_seconds=0.0))
    state = state.accept(_outcome(Fidelity.COMPILE, gpu_seconds=0.0))
    failed = _outcome(Fidelity.MICRO, failure=EvaluationFailure.VERIFY)

    # When the verification failure is accepted and another stage is submitted.
    stopped = state.accept(failed)

    # Then failure is terminal and further promotion is forbidden.
    with pytest.raises(GpuSearchError, match="stopped"):
        stopped.accept(_outcome(Fidelity.MICRO, report=VerificationReportId("r"), admission=TimingAdmission(TimingAdmissionId("a"), VerificationReportId("r"), BackendId("cuda"))))


def test_promotion_rejects_report_and_backend_mismatch() -> None:
    # Given successful static and compile outcomes.
    state = PromotionState().accept(_outcome(Fidelity.STATIC, gpu_seconds=0.0))
    state = state.accept(_outcome(Fidelity.COMPILE, gpu_seconds=0.0))

    # When an admission refers to a different report or backend.
    mismatched = _outcome(
        Fidelity.MICRO,
        report=VerificationReportId("report-a"),
        admission=TimingAdmission(TimingAdmissionId("admission-a"), VerificationReportId("report-b"), BackendId("other")),
    )

    # Then promotion fails closed.
    with pytest.raises(GpuSearchError, match="mismatch"):
        state.accept(mismatched)


@pytest.mark.parametrize(
    "metrics",
    [
        (math.nan, 1.0, 1.0, 1.0), (1.0, math.nan, 1.0, 1.0),
        (1.0, 1.0, math.nan, 1.0), (1.0, 1.0, 1.0, math.nan),
        (math.inf, 1.0, 1.0, 1.0), (1.0, math.inf, 1.0, 1.0),
        (1.0, 1.0, math.inf, 1.0), (1.0, 1.0, 1.0, math.inf),
        (-0.1, 1.0, 1.0, 1.0), (1.0, -0.1, 1.0, 1.0),
        (1.0, 1.0, -0.1, 1.0), (1.0, 1.0, 1.0, -0.1),
    ],
)
def test_invalid_nonfinite_or_negative_metrics_are_rejected(metrics: tuple[float, float, float, float]) -> None:
    # Given a nonfinite or negative measurement.
    # When it crosses the typed attempt boundary.
    # Then construction rejects it.
    with pytest.raises(GpuSearchError, match="finite and nonnegative"):
        AttemptOutcome(_identity(), CandidateParameters("candidate-a", 1, 1, 1), Fidelity.FULL_TUNING, 1_000, 900, metrics[0], metrics[1], metrics[2], metrics[3], None, None, None)


def test_budget_keeps_twenty_nonimprovements_as_an_explicit_primitive() -> None:
    # Given the default real-loop budget.
    # When its stagnation accounting primitive is inspected.
    # Then it is exactly twenty attempts.
    assert SearchBudget().nonimprovement_limit == 20


def test_budget_rejects_noncanonical_timeout_and_vram_limits() -> None:
    # Given a caller attempting to change sealed physical limits.
    # When the budget is constructed.
    # Then it rejects each noncanonical value.
    with pytest.raises(GpuSearchError, match="sealed"):
        SearchBudget(compile_timeout_seconds=119.0)
    with pytest.raises(GpuSearchError, match="sealed"):
        SearchBudget(vram_fraction=0.91)
