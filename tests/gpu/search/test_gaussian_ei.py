from __future__ import annotations

import math

import pytest

import opop.gpu.search.surrogate as surrogate
from opop.gpu.artifacts import ArtifactKind, ArtifactStore
from opop.gpu.search.analytical import DeterministicAnalyticalAdapter
from opop.gpu.search.domain import ALLOWED_SEEDS, Architecture, CandidateParameters, Counters, GpuSearchError, OperationFamily, SearchBudget, SearchSuite, StopReason
from opop.gpu.search.evaluator import DeterministicSyntheticEvaluator
from opop.gpu.search.identity import CampaignContext, SearchContext, decode_campaign_context
from opop.gpu.search.journal import CampaignJournal
from opop.gpu.search.loop import SearchArtifacts, SearchConfig, run_search
from opop.gpu.search.mutation import RewriteKind, mixed_rewrites
from opop.gpu.search.replay import CampaignReplayRequest, replay_search
from opop.gpu.search.surrogate import AcquisitionKind, AcquisitionParameters, AcquisitionStrategy, Observation, ObservationModel


@pytest.mark.parametrize(
    ("mean", "best", "improvement", "sigma"),
    ((11.0, 10.0, 0.0, 2.0), (9.5, 10.0, 0.5, 3.0), (10.5, 10.0, 0.5, 4.0)),
)
def test_gaussian_expected_improvement_matches_standard_normal_formula(
    mean: float,
    best: float,
    improvement: float,
    sigma: float,
) -> None:
    # Given a predictive mean, incumbent, improvement margin, and positive sigma.
    delta = mean - best - improvement
    z = delta / sigma
    expected = delta * 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
    expected += sigma * math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)

    # When Gaussian expected improvement is evaluated.
    actual = surrogate.gaussian_expected_improvement(mean, sigma, best, improvement)

    # Then it equals delta*Phi(z) + sigma*phi(z).
    assert actual == pytest.approx(expected)


@pytest.mark.parametrize(("mean", "best", "improvement", "expected"), ((12.0, 10.0, 0.5, 1.5), (9.0, 10.0, 0.5, 0.0)))
def test_gaussian_expected_improvement_uses_positive_delta_when_sigma_is_zero(
    mean: float,
    best: float,
    improvement: float,
    expected: float,
) -> None:
    # Given an exact deterministic model estimate.
    # When Gaussian expected improvement is evaluated with zero uncertainty.
    actual = surrogate.gaussian_expected_improvement(mean, 0.0, best, improvement)

    # Then only positive adjusted improvement remains.
    assert actual == expected


@pytest.mark.parametrize("z", (-8.0, -9.0))
def test_gaussian_expected_improvement_is_stable_in_lower_tail(z: float) -> None:
    # Given an adjusted improvement deep in the lower Gaussian tail.
    sigma = 1.0
    expected = z * 0.5 * math.erfc(-z / math.sqrt(2.0))
    expected += sigma * math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)

    # When expected improvement is evaluated without external numerical packages.
    actual = surrogate.gaussian_expected_improvement(z, sigma, 0.0, 0.0)

    # Then the small positive tail retains full double-precision accuracy.
    assert actual == pytest.approx(expected, rel=1e-12, abs=0.0)


def test_gaussian_expected_improvement_rejects_invalid_inputs() -> None:
    # Given invalid uncertainty or an adjusted improvement that is not finite.
    # When Gaussian expected improvement is evaluated, then it fails closed.
    with pytest.raises(ValueError, match="uncertainty must be finite and non-negative"):
        surrogate.gaussian_expected_improvement(1.0, -1.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="adjusted improvement must be finite"):
        surrogate.gaussian_expected_improvement(float("inf"), 1.0, 0.0, 0.0)


def test_gaussian_ei_prefers_stronger_mean_over_raw_uncertainty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given a fitted model where legacy EI's additive uncertainty favors a risky candidate.
    observed = (
        Observation(CandidateParameters("observed-low", 2, 2, 1), 0.0),
        Observation(CandidateParameters("observed-best", 4, 2, 1), 10.0),
    )
    model = ObservationModel()
    model.fit(observed)
    safer = CandidateParameters("safer", 8, 2, 1)
    risky = CandidateParameters("risky", 2, 8, 1)
    estimates = {safer.id: (12.0, 0.1), risky.id: (11.0, 3.0)}

    def estimate(_model: ObservationModel, candidate: CandidateParameters) -> tuple[float, float]:
        return estimates[candidate.id]

    monkeypatch.setattr(ObservationModel, "estimate", estimate)

    # When both explicit EI modes score the same deterministic pool.
    legacy = AcquisitionStrategy(AcquisitionParameters(AcquisitionKind.EI)).choose((safer, risky), model)
    gaussian = AcquisitionStrategy(AcquisitionParameters(AcquisitionKind.GAUSSIAN_EI)).choose((safer, risky), model)

    # Then Gaussian EI discounts unsupported variance instead of adding all of it.
    assert legacy.candidate is risky
    assert gaussian.candidate is safer


def test_gaussian_ei_rejects_nonpositive_model_means(monkeypatch: pytest.MonkeyPatch) -> None:
    # Given one positive candidate and one high-uncertainty candidate with a nonpositive prediction.
    observed = (
        Observation(CandidateParameters("observed-low", 2, 2, 1), 1.0),
        Observation(CandidateParameters("observed-best", 4, 2, 1), 10.0),
    )
    model = ObservationModel()
    model.fit(observed)
    positive = CandidateParameters("positive", 8, 2, 1)
    nonpositive = CandidateParameters("nonpositive", 2, 8, 1)
    estimates = {positive.id: (1.0, 0.1), nonpositive.id: (0.0, 100.0)}

    def estimate(_model: ObservationModel, candidate: CandidateParameters) -> tuple[float, float]:
        return estimates[candidate.id]

    monkeypatch.setattr(ObservationModel, "estimate", estimate)
    strategy = AcquisitionStrategy(AcquisitionParameters(AcquisitionKind.GAUSSIAN_EI))

    # When the mixed pool is scored, then only the positive prediction can win.
    assert strategy.choose((positive, nonpositive), model).candidate is positive

    # When every prediction is nonpositive, then selection fails closed.
    estimates[positive.id] = (-1.0, 100.0)
    with pytest.raises(GpuSearchError, match="acquisition value must be finite"):
        strategy.choose((positive, nonpositive), model)


def _campaign(store: ArtifactStore, kind: AcquisitionKind) -> CampaignContext:
    identifiers = tuple(store.add(ArtifactKind.MANIFEST, f"context.{index}".encode()) for index in range(8))
    rewrites = tuple(rewrite for rewrite_kind in RewriteKind for rewrite in mixed_rewrites(rewrite_kind))
    return CampaignContext(
        SearchContext(*identifiers),
        ALLOWED_SEEDS[0],
        OperationFamily.MATMUL,
        Architecture.H100,
        SearchSuite.TUNING,
        SearchBudget(proposals=12, compiles=12, micro=12, representative=12, full_evaluations=12, gpu_seconds=120.0),
        AcquisitionParameters(kind, seed=ALLOWED_SEEDS[0]),
        rewrites,
        (CandidateParameters("root", 2, 2, 1), CandidateParameters("ladder", 524288, 2, 1)),
        available_vram_bytes=16 * 1024 * 1024 * 1024,
    )


def test_gaussian_ei_campaign_context_round_trips_canonically(tmp_path) -> None:
    # Given a campaign explicitly configured for Gaussian EI.
    campaign = _campaign(ArtifactStore(tmp_path / "objects"), AcquisitionKind.GAUSSIAN_EI)

    # When its identity is encoded and decoded.
    decoded = decode_campaign_context(campaign.encode())

    # Then the acquisition kind and canonical bytes survive the round trip.
    assert decoded.acquisition.kind is AcquisitionKind.GAUSSIAN_EI
    assert decoded.encode() == campaign.encode()


def test_gaussian_ei_improves_synthetic_large_kernel_campaign_quality(tmp_path) -> None:
    # Given identical large-kernel campaigns under a constrained 16GB feasibility cap.
    analytical = DeterministicAnalyticalAdapter(16 * 1024 * 1024 * 1024)
    evaluator = DeterministicSyntheticEvaluator(
        score=lambda candidate: float(candidate.tile_m * candidate.tile_n * candidate.stages)
        / (1 + abs(candidate.tile_m.bit_length() - candidate.tile_n.bit_length()))
    )
    legacy_store = ArtifactStore(tmp_path / "legacy-objects")
    gaussian_store = ArtifactStore(tmp_path / "gaussian-objects")
    legacy_campaign = _campaign(legacy_store, AcquisitionKind.EI)
    gaussian_campaign = _campaign(gaussian_store, AcquisitionKind.GAUSSIAN_EI)

    # When both modes search the same numeric frontier with the same seed and budget.
    legacy = run_search(SearchConfig(legacy_campaign, evaluator, analytical, legacy_store, SearchArtifacts(tmp_path / "legacy-cache", tmp_path / "legacy.jsonl")))
    gaussian = run_search(SearchConfig(gaussian_campaign, evaluator, analytical, gaussian_store, SearchArtifacts(tmp_path / "gaussian-cache", tmp_path / "gaussian.jsonl")))

    # Then Gaussian EI returns a more valuable feasible kernel that fills the device.
    assert legacy.incumbent is not None and gaussian.incumbent is not None
    assert (legacy.incumbent.candidate.tile_m, legacy.incumbent.candidate.tile_n, legacy.incumbent.candidate.stages) == (6, 5, 524288)
    assert (gaussian.incumbent.candidate.tile_m, gaussian.incumbent.candidate.tile_n, gaussian.incumbent.candidate.stages) == (2, 2, 4194304)
    assert gaussian.incumbent.score == 16777216.0 > legacy.incumbent.score == 15728640.0
    assert gaussian.incumbent.candidate.required_vram_bytes == 16 * 1024 * 1024 * 1024
    assert gaussian.incumbent.candidate.required_vram_bytes > legacy.incumbent.candidate.required_vram_bytes
    assert gaussian.counters == legacy.counters
    assert gaussian.stop_reason == legacy.stop_reason

    replayed = replay_search(CampaignReplayRequest(CampaignJournal(gaussian.journal_path), gaussian_campaign, gaussian_store, tmp_path / "gaussian-cache"))
    assert replayed.incumbent == gaussian.incumbent

def _campaign_at(store: ArtifactStore, kind: AcquisitionKind, *, seed: int, proposals: int, vram_gb: int) -> CampaignContext:
    identifiers = tuple(store.add(ArtifactKind.MANIFEST, f"context.{index}".encode()) for index in range(8))
    rewrites = tuple(rewrite for rewrite_kind in RewriteKind for rewrite in mixed_rewrites(rewrite_kind))
    return CampaignContext(
        SearchContext(*identifiers),
        seed,
        OperationFamily.MATMUL,
        Architecture.H100,
        SearchSuite.TUNING,
        SearchBudget(proposals=proposals, compiles=proposals, micro=proposals, representative=proposals, full_evaluations=proposals, gpu_seconds=10.0 * proposals),
        AcquisitionParameters(kind, seed=seed),
        rewrites,
        (CandidateParameters("root", 2, 2, 1), CandidateParameters("ladder", 524288, 2, 1)),
        available_vram_bytes=vram_gb * 1024 * 1024 * 1024,
    )


@pytest.mark.parametrize("seed", ALLOWED_SEEDS)
def test_gaussian_ei_diverges_from_legacy_ei_under_identical_budget(tmp_path, seed: int) -> None:
    # Given a 40GB large-kernel campaign where both EI kinds are evaluated with the same seed and budget.
    vram_bytes = 40 * 1024 * 1024 * 1024
    analytical = DeterministicAnalyticalAdapter(vram_bytes)
    evaluator = DeterministicSyntheticEvaluator(score=lambda candidate: float(candidate.tile_m * candidate.tile_n + candidate.stages), available_vram_bytes=vram_bytes)
    legacy_store = ArtifactStore(tmp_path / f"legacy-objects-{seed}")
    gaussian_store = ArtifactStore(tmp_path / f"gaussian-objects-{seed}")
    legacy_campaign = _campaign_at(legacy_store, AcquisitionKind.EI, seed=seed, proposals=8, vram_gb=40)
    gaussian_campaign = _campaign_at(gaussian_store, AcquisitionKind.GAUSSIAN_EI, seed=seed, proposals=8, vram_gb=40)

    # When both modes search the same numeric frontier under identical budgets.
    legacy = run_search(SearchConfig(legacy_campaign, evaluator, analytical, legacy_store, SearchArtifacts(tmp_path / f"legacy-cache-{seed}", tmp_path / f"legacy-{seed}.jsonl")))
    gaussian = run_search(SearchConfig(gaussian_campaign, evaluator, analytical, gaussian_store, SearchArtifacts(tmp_path / f"gaussian-cache-{seed}", tmp_path / f"gaussian-{seed}.jsonl")))

    # Then the observable search surface is identical...
    assert legacy.stop_reason is StopReason.PROPOSAL_CAP
    assert gaussian.stop_reason is StopReason.PROPOSAL_CAP
    expected = Counters(proposals=8, compiles=8, micro=8, representative=8, full_evaluations=8, gpu_seconds=40.0)
    assert legacy.counters == expected
    assert gaussian.counters == expected
    assert len(legacy.journal) == 8
    assert len(gaussian.journal) == 8
    assert legacy.incumbent is not None and gaussian.incumbent is not None
    assert legacy.incumbent.score == gaussian.incumbent.score
    assert legacy.incumbent.candidate.required_vram_bytes == gaussian.incumbent.candidate.required_vram_bytes

    # ...but the incumbent kernel shapes diverge: legacy EI prefers a wide tile, Gaussian EI a deep tile.
    assert legacy.incumbent.candidate.tile_n != gaussian.incumbent.candidate.tile_n
    assert legacy.incumbent.candidate != gaussian.incumbent.candidate
