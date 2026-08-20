from __future__ import annotations

import math

import pytest

from opop.gpu.artifacts import sha256_id
from opop.gpu.search.budget import (
    BudgetState,
    StageCostEstimate,
    StopEvidence,
    admit_proposal,
    reconcile,
    release,
    reserve,
)
from opop.gpu.search.domain import (
    Architecture,
    CandidateParameters,
    Counters,
    EvaluationFailure,
    Fidelity,
    GpuSearchError,
    OperationFamily,
    SearchBudget,
    SearchSuite,
    StopReason,
)
from opop.gpu.search.evaluator import DeterministicSyntheticEvaluator, StageEvaluation
from opop.gpu.search.identity import SearchCacheIdentity, SearchContext, candidate_id


def _identity(stage: Fidelity = Fidelity.STATIC) -> SearchCacheIdentity:
    context = SearchContext(*(sha256_id(value.encode()) for value in (
        "policy", "semantic", "environment", "compiler", "backend", "input", "suite", "method",
    )))
    candidate = _candidate()
    return SearchCacheIdentity(context, 17, OperationFamily.FUSION, Architecture.H100, SearchSuite.TUNING, sha256_id(b"schedule"), candidate_id(candidate), stage)


def _candidate() -> CandidateParameters:
    return CandidateParameters(str(sha256_id(b"candidate")), 1, 1, 1)


def test_reserve_reconciles_actual_gpu_seconds_and_releases_unused_capacity() -> None:
    # Given a proposed static stage with less actual than reserved GPU time.
    initial = admit_proposal(BudgetState(), SearchBudget(gpu_seconds=10.0))
    assert isinstance(initial, BudgetState)

    # When its reservation is reconciled and a later reservation is released.
    reserved = reserve(initial, SearchBudget(gpu_seconds=10.0), _identity(), StageCostEstimate(2.0, 4.0))
    assert not isinstance(reserved, StopEvidence)
    state, reservation = reserved
    reconciled = reconcile(state, reservation, 2.5)
    later = reserve(reconciled, SearchBudget(gpu_seconds=10.0), _identity(Fidelity.COMPILE), StageCostEstimate(1.0, 2.0))
    assert not isinstance(later, StopEvidence)
    released = release(later[0], later[1])

    # Then every stage charges actual GPU seconds and outstanding capacity is exact.
    assert reconciled.counters.gpu_seconds == 2.5
    assert reconciled.reserved_gpu_seconds == 0.0
    assert released.counters.gpu_seconds == 2.5
    assert released.reserved_gpu_seconds == 0.0


def test_reservation_denial_is_transactional_and_never_calls_evaluator() -> None:
    # Given an almost exhausted budget and an evaluator that could otherwise run.
    state = BudgetState(Counters(gpu_seconds=9.0))
    evaluator = DeterministicSyntheticEvaluator()

    # When the maximum reservation exceeds the remaining capacity.
    result = reserve(state, SearchBudget(gpu_seconds=10.0), _identity(), StageCostEstimate(0.5, 1.1))

    # Then denial returns stop evidence without mutating counters or invoking evaluation.
    assert isinstance(result, StopEvidence)
    assert result.reason is StopReason.GPU_SECONDS_CAP
    assert state == BudgetState(Counters(gpu_seconds=9.0))
    assert evaluator.call_count == 0


@pytest.mark.parametrize("stage", tuple(Fidelity))
def test_stage_reservation_admits_every_counter_boundary(stage: Fidelity) -> None:
    # Given exactly one slot in every budget dimension and an admitted proposal.
    admitted = admit_proposal(BudgetState(), SearchBudget(proposals=1, compiles=1, micro=1, representative=1, full_evaluations=1))
    assert isinstance(admitted, BudgetState)

    # When a stage acquires its exact maximum reservation.
    result = reserve(admitted, SearchBudget(proposals=1, compiles=1, micro=1, representative=1, full_evaluations=1), _identity(stage), StageCostEstimate(0.0, 0.0))

    # Then only the requested stage counter is consumed.
    assert not isinstance(result, StopEvidence)
    state, _ = result
    assert getattr(state.counters, {Fidelity.STATIC: "proposals", Fidelity.COMPILE: "compiles", Fidelity.MICRO: "micro", Fidelity.REPRESENTATIVE: "representative", Fidelity.FULL_TUNING: "full_evaluations"}[stage]) == 1


def test_cost_and_reconciliation_reject_invalid_or_over_reserved_values() -> None:
    # Given malformed estimates and a valid live reservation.
    with pytest.raises(GpuSearchError, match="finite"):
        StageCostEstimate(math.nan, 1.0)
    with pytest.raises(GpuSearchError, match="maximum"):
        StageCostEstimate(2.0, 1.0)
    admitted = admit_proposal(BudgetState(), SearchBudget(gpu_seconds=3.0))
    assert isinstance(admitted, BudgetState)
    result = reserve(admitted, SearchBudget(gpu_seconds=3.0), _identity(), StageCostEstimate(1.0, 2.0))
    assert not isinstance(result, StopEvidence)

    # When a backend reports more actual GPU time than it reserved.
    # Then the contract fails closed.
    with pytest.raises(GpuSearchError, match="reservation"):
        reconcile(result[0], result[1], 2.1)


def test_five_stage_campaign_charges_cumulative_actual_gpu_seconds() -> None:
    # Given a campaign with one proposal and room for all five ladder stages.
    budget = SearchBudget(gpu_seconds=10.0)
    admitted = admit_proposal(BudgetState(), budget)
    assert isinstance(admitted, BudgetState)
    state = admitted

    # When every stage reserves two seconds but reports one actual second.
    for stage in Fidelity:
        result = reserve(state, budget, _identity(stage), StageCostEstimate(1.0, 2.0))
        assert not isinstance(result, StopEvidence)
        state = reconcile(result[0], result[1], 1.0)

    # Then all five actual charges accumulate while no reservation remains live.
    assert state.counters == Counters(proposals=1, compiles=1, micro=1, representative=1, full_evaluations=1, gpu_seconds=5.0)
    assert state.reserved_gpu_seconds == 0.0


def test_stage_evaluation_requires_exact_successful_full_score_and_cache_parity() -> None:
    # Given one full-stage reservation and deterministic synthetic backend.
    admitted = admit_proposal(BudgetState(), SearchBudget(gpu_seconds=5.0))
    assert isinstance(admitted, BudgetState)
    identity = _identity(Fidelity.FULL_TUNING)
    reserved = reserve(admitted, SearchBudget(gpu_seconds=5.0), identity, StageCostEstimate(1.0, 1.0))
    assert not isinstance(reserved, StopEvidence)
    evaluator = DeterministicSyntheticEvaluator(score=lambda _: 7.0)

    # When the same stage is evaluated through a reservation and returned from cache.
    evaluation = evaluator.evaluate(identity, _candidate(), reserved[1])
    cached = evaluator.cached(identity, evaluation)

    # Then exact identity, score, artifacts, and GPU charge remain identical.
    assert isinstance(evaluation, StageEvaluation)
    assert evaluation.identity == identity
    assert evaluation.score == 7.0
    assert evaluation.artifacts == cached.artifacts
    assert evaluation.outcome.gpu_seconds == cached.outcome.gpu_seconds == 1.0
    assert evaluator.call_count == 1


@pytest.mark.parametrize("available_vram,expect_oom", [
    (None, False),
    (0, True),
    (1024, False),
    (1023, True),
])
def test_evaluator_oom_boundary_at_micro_stage(available_vram: int | None, expect_oom: bool) -> None:
    # Given a MICRO-stage reservation for a 1x1x1 candidate whose VRAM is exactly 1024 bytes.
    admitted = admit_proposal(BudgetState(), SearchBudget(gpu_seconds=5.0))
    assert isinstance(admitted, BudgetState)
    identity = _identity(Fidelity.MICRO)
    reserved = reserve(admitted, SearchBudget(gpu_seconds=5.0), identity, StageCostEstimate(1.0, 1.0))
    assert not isinstance(reserved, StopEvidence)
    evaluator = DeterministicSyntheticEvaluator(score=lambda _: 7.0, available_vram_bytes=available_vram)

    # When the candidate is evaluated at MICRO.
    evaluation = evaluator.evaluate(identity, _candidate(), reserved[1])

    # Then the OOM gate fires exactly when the candidate exceeds the declared ceiling.
    if expect_oom:
        assert evaluation.outcome.failure is EvaluationFailure.OOM
    else:
        assert evaluation.outcome.failure is None


def test_evaluator_rejects_negative_available_vram() -> None:
    with pytest.raises(GpuSearchError, match="available VRAM must be nonnegative"):
        DeterministicSyntheticEvaluator(available_vram_bytes=-1)
