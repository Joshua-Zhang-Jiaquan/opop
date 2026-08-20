from __future__ import annotations

import pytest

from opop.gpu.search.domain import CandidateParameters, GpuSearchError
from opop.gpu.search.surrogate import (
    AblationMode,
    AcquisitionKind,
    AcquisitionParameters,
    AcquisitionPhase,
    AcquisitionState,
    AcquisitionStrategy,
    ObservationRecord,
)


class SpyAdapter:
    def __init__(self, accepted: set[str]) -> None:
        self.accepted = accepted
        self.calls = 0

    def feasible(self, candidate: CandidateParameters) -> bool:
        self.calls += 1
        return candidate.id in self.accepted


def _candidates() -> tuple[CandidateParameters, ...]:
    return (
        CandidateParameters("small", 2, 2, 1),
        CandidateParameters("wide", 8, 2, 1),
        CandidateParameters("fast", 8, 8, 2),
    )


@pytest.mark.parametrize("kind", (AcquisitionKind.EI, AcquisitionKind.GAUSSIAN_EI, AcquisitionKind.UCB))
def test_acquisition_phases_are_explicit_and_observations_are_full_finite_results(
    kind: AcquisitionKind,
) -> None:
    # Given a hybrid EI strategy and two successful full observations.
    candidates = _candidates()
    strategy = AcquisitionStrategy(AcquisitionParameters(kind, seed=17))
    empty = AcquisitionState()

    # When observations accumulate, then the state moves from bootstrap to model scoring.
    bootstrap = strategy.decide(candidates, empty)
    state = empty.observe(ObservationRecord(candidates[0], 1.0)).observe(ObservationRecord(candidates[1], 3.0))
    model = strategy.decide(candidates, state)

    # Then every decision binds its input state and deterministic seed.
    assert bootstrap.phase is AcquisitionPhase.BOOTSTRAP
    assert model.phase is AcquisitionPhase.MODEL
    assert model.state == state
    assert model.pool == candidates
    assert model.schedule_id
    assert bootstrap.seed == strategy.subseed(empty.draw_index)
    with pytest.raises(GpuSearchError, match="finite"):
        ObservationRecord(candidates[0], float("nan"))
    with pytest.raises(GpuSearchError, match="successful full"):
        ObservationRecord(candidates[0], 1.0, successful=False)


def test_acquisition_ablation_modes_have_no_hidden_fallbacks() -> None:
    # Given each ablation mode and an adapter that excludes one candidate.
    candidates = _candidates()
    adapter = SpyAdapter({"small", "wide"})

    # When numerical-only selects randomly, then it never calls the analytical adapter.
    numerical = AcquisitionStrategy(AcquisitionParameters(AcquisitionKind.RANDOM, seed=17, mode=AblationMode.NUMERICAL_ONLY))
    first = numerical.decide(candidates, AcquisitionState(), adapter)
    second = numerical.decide(candidates, AcquisitionState(), adapter)
    assert first.phase is AcquisitionPhase.RANDOM
    assert first == second
    assert adapter.calls == 0

    # Then hybrid filters feasibility before choosing and analytical-only only admits ANALYTICAL.
    hybrid = AcquisitionStrategy(AcquisitionParameters(AcquisitionKind.RANDOM, seed=17))
    assert hybrid.decide(candidates, AcquisitionState(), adapter).candidate.id in adapter.accepted
    analytical = AcquisitionStrategy(AcquisitionParameters(AcquisitionKind.ANALYTICAL, mode=AblationMode.ANALYTICAL_ONLY))
    assert analytical.decide(candidates, AcquisitionState(), adapter).phase is AcquisitionPhase.ANALYTICAL
    assert adapter.calls > 0
    with pytest.raises(GpuSearchError, match="analytical-only"):
        AcquisitionStrategy(AcquisitionParameters(AcquisitionKind.EI, mode=AblationMode.ANALYTICAL_ONLY))


def test_acquisition_rejects_empty_feasible_pool_and_invalid_model_values() -> None:
    # Given an adapter that rejects every candidate and a model-scoring state.
    candidates = _candidates()
    rejected = SpyAdapter(set())
    hybrid = AcquisitionStrategy(AcquisitionParameters(AcquisitionKind.RANDOM))

    # When no feasible choice or candidate pool exists, then selection fails closed.
    with pytest.raises(GpuSearchError, match="rejected"):
        hybrid.decide(candidates, AcquisitionState(), rejected)
    with pytest.raises(GpuSearchError, match="empty"):
        hybrid.decide((), AcquisitionState())
