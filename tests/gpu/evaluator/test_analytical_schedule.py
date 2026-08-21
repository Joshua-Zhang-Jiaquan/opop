"""Tests for the analytical schedule evaluator (plan todo 12): real STATIC
pipeline, typed analytical degradation of the GPU stages, and the roofline
score model."""

from __future__ import annotations

import pytest

from opop.gpu.artifacts import sha256_id
from opop.gpu.contracts import DType
from opop.gpu.evaluator import NUM_SMS_SM89, AnalyticalScheduleEvaluator
from opop.gpu.experiments import fa_split, preregistration
from opop.gpu.experiments.fa_census import default_cpu_environment
from opop.gpu.frontends import SdpaPhase, SdpaProblem
from opop.gpu.search.budget import StageCostEstimate, StageReservation
from opop.gpu.search.domain import (
    Architecture,
    CandidateParameters,
    EvaluationFailure,
    Fidelity,
    OperationFamily,
    SearchSuite,
)
from opop.gpu.search.identity import SearchCacheIdentity, SearchContext, candidate_id, schedule_id
from opop.gpu.search.roofline import SM89_SPEC

_VRAM = 24 * 1024**3


def _problem() -> SdpaProblem:
    return SdpaProblem(1, 1024, 1024, 16, 4, 128, DType.FP16, True, SdpaPhase.FORWARD)


def _evaluator() -> AnalyticalScheduleEvaluator:
    split = fa_split.split_manifest(preregistration.sealed_hash())
    suite = fa_split.tuning_suite_manifest(split)
    return AnalyticalScheduleEvaluator(_problem(), default_cpu_environment(), suite, _VRAM)


def _identity(candidate: CandidateParameters, fidelity: Fidelity) -> SearchCacheIdentity:
    context = SearchContext(
        *(
            sha256_id(f"fa-evaluator-test:{label}".encode())
            for label in (
                "policy", "semantic", "environment", "compiler",
                "backend", "input", "suite", "method",
            )
        )
    )
    return SearchCacheIdentity(
        context, 17, OperationFamily.ATTENTION, Architecture.SM89, SearchSuite.TUNING,
        schedule_id(candidate), candidate_id(candidate), fidelity,
    )


def _reservation(identity: SearchCacheIdentity) -> StageReservation:
    return StageReservation(identity, StageCostEstimate(0.0, 0.0))


def test_static_stage_runs_the_real_pipeline() -> None:
    evaluator = _evaluator()
    candidate = CandidateParameters("c.valid", 32, 32, 2)
    identity = _identity(candidate, Fidelity.STATIC)
    evaluation = evaluator.evaluate(identity, candidate, _reservation(identity))
    assert evaluation.outcome.failure is None
    assert evaluation.outcome.stage is Fidelity.STATIC
    assert evaluation.score is None


def test_static_stage_rejects_unmappable_candidates() -> None:
    evaluator = _evaluator()
    candidate = CandidateParameters("c.bad", 15, 32, 2)
    identity = _identity(candidate, Fidelity.STATIC)
    evaluation = evaluator.evaluate(identity, candidate, _reservation(identity))
    assert evaluation.outcome.failure is EvaluationFailure.REJECTED
    assert evaluation.failure_artifact_id is not None


@pytest.mark.parametrize(
    "fidelity", [Fidelity.COMPILE, Fidelity.MICRO, Fidelity.REPRESENTATIVE]
)
def test_gpu_stages_degrade_to_analytical_outcomes(fidelity: Fidelity) -> None:
    evaluator = _evaluator()
    candidate = CandidateParameters("c.valid", 32, 32, 2)
    identity = _identity(candidate, fidelity)
    evaluation = evaluator.evaluate(identity, candidate, _reservation(identity))
    assert evaluation.outcome.failure is None
    assert evaluation.outcome.stage is fidelity
    assert evaluation.score is None
    assert evaluation.outcome.gpu_seconds == 0.0
    assert evaluation.outcome.verification_report_id is not None
    assert evaluation.outcome.timing_admission is not None


def test_full_tuning_carries_the_analytical_score() -> None:
    evaluator = _evaluator()
    candidate = CandidateParameters("c.valid", 32, 32, 2)
    identity = _identity(candidate, Fidelity.FULL_TUNING)
    evaluation = evaluator.evaluate(identity, candidate, _reservation(identity))
    assert evaluation.outcome.failure is None
    assert evaluation.score == pytest.approx(evaluator.analytical_score(candidate))


def test_analytical_score_prefers_larger_blocks_and_is_deterministic() -> None:
    evaluator = _evaluator()
    small = CandidateParameters("c.small", 16, 32, 2)
    large = CandidateParameters("c.large", 128, 32, 2)
    assert evaluator.analytical_score(large) > evaluator.analytical_score(small)
    same_block = CandidateParameters("c.same", 128, 64, 3)
    assert evaluator.analytical_score(same_block) == evaluator.analytical_score(large)


def test_analytical_score_matches_the_wave_model() -> None:
    evaluator = _evaluator()
    candidate = CandidateParameters("c.valid", 32, 32, 2)
    blocks = -(-1024 // 32) * 1 * 16
    waves = -(-blocks // NUM_SMS_SM89)
    roofline = evaluator._roofline
    expected = -(
        max(roofline.compute_seconds, roofline.memory_seconds)
        + waves * SM89_SPEC.launch_overhead_seconds
    )
    assert evaluator.analytical_score(candidate) == pytest.approx(expected)


def test_estimates_consume_no_gpu_time_and_backend_is_analytical() -> None:
    evaluator = _evaluator()
    candidate = CandidateParameters("c.valid", 32, 32, 2)
    identity = _identity(candidate, Fidelity.STATIC)
    assert evaluator.estimate(identity, candidate) == StageCostEstimate(0.0, 0.0)
    assert evaluator.backend == sha256_id(b"opop.gpu.evaluator.analytical-schedule.v1")
    assert evaluator.score_upper_bound is None
