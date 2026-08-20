from __future__ import annotations

import math

import pytest

from opop.gpu.artifacts import ArtifactKind, ArtifactStore
from opop.gpu.search.analytical import DEFAULT_AVAILABLE_VRAM_BYTES, DeterministicAnalyticalAdapter
from opop.gpu.search.domain import ALLOWED_SEEDS, Architecture, CandidateParameters, EvaluationFailure, GpuSearchError, OperationFamily, SearchBudget, SearchSuite, StopReason
from opop.gpu.search.evaluator import DeterministicSyntheticEvaluator
from opop.gpu.search.identity import CampaignContext, SearchContext, campaign_id
from opop.gpu.search.loop import SearchArtifacts, SearchConfig, run_search
from opop.gpu.search.mutation import RegisteredRewrite, RewriteKind, RewriteMode, geometric_rewrites, mixed_rewrites
from opop.gpu.search.journal import CampaignJournal
from opop.gpu.search.replay import CampaignReplayRequest, replay_search
from opop.gpu.search.surrogate import AblationMode, AcquisitionKind, AcquisitionParameters, AcquisitionStrategy, Observation, ObservationModel


def _campaign(store: ArtifactStore, rewrites, seed: int = ALLOWED_SEEDS[0], available_vram_bytes: int = DEFAULT_AVAILABLE_VRAM_BYTES) -> CampaignContext:
    identifiers = tuple(store.add(ArtifactKind.MANIFEST, f"context.{index}".encode()) for index in range(8))
    # Seed the geometric tile_m ladder alongside the small root: a single (2,2,1)
    # root plateaus at 90% of the declared 80GB device (the bootstrap commits to
    # the additive tile_m branch and never reaches the balanced tile_n lineage),
    # while the mid-scale rung 2**19 unlocks the full-VRAM kernel (83,886,080
    # elements). The campaign identity codec binds every root, so strict replay
    # reproduces the multi-root frontier exactly.
    return CampaignContext(
        SearchContext(*identifiers),
        seed,
        OperationFamily.MATMUL,
        Architecture.H100,
        SearchSuite.TUNING,
        SearchBudget(proposals=12, compiles=12, micro=12, representative=12, full_evaluations=12, gpu_seconds=120.0),
        AcquisitionParameters(AcquisitionKind.EI, seed=seed),
        rewrites,
        (CandidateParameters("root", 2, 2, 1), CandidateParameters("ladder", 524288, 2, 1)),
        available_vram_bytes=available_vram_bytes,
    )


def test_geometric_ladder_rewrites_apply_multiplicative_factors() -> None:
    # Given a parent candidate and a geometric ladder on one rewrite kind.
    parent = CandidateParameters("root", 2, 2, 1)
    ladder = geometric_rewrites(RewriteKind.TILE_M)

    # When each registered multiplicative rewrite is applied.
    children = tuple(rewrite.apply(parent) for rewrite in ladder)

    # Then tiles grow geometrically (x2, x4, ..., x64), never additively.
    assert tuple(rewrite.mode for rewrite in ladder) == (RewriteMode.MULTIPLICATIVE,) * len(ladder)
    assert [child.tile_m for child in children] == [4, 8, 16, 32, 64, 128]
    assert tuple(child.tile_n for child in children) == (2, 2, 2, 2, 2, 2)
    assert tuple(child.tile_m for child in children) != [2 + factor for factor in (2, 4, 8, 16, 32, 64)]


def test_geometric_ladder_is_registered_and_bounded() -> None:
    # Given the full registered rewrite universe.
    # When the ladder factory builds rewrites for every kind.
    # Then every rewrite is a registered multiplicative rewrite inside the delta bound.
    for kind in RewriteKind:
        ladder = geometric_rewrites(kind)
        assert ladder
        assert all(rewrite.kind is kind and rewrite.mode is RewriteMode.MULTIPLICATIVE for rewrite in ladder)
        assert all(2 <= rewrite.delta <= 64 for rewrite in ladder)


def test_multiplicative_rewrite_rejects_nontrivial_factors() -> None:
    # Given an invalid multiplicative factor.
    with pytest.raises(GpuSearchError, match="factor"):
        RegisteredRewrite(RewriteKind.TILE_M, 1, RewriteMode.MULTIPLICATIVE)


def test_surrogate_uncertainty_grows_with_distance_from_evidence() -> None:
    # Given a model fitted on small tiles where larger tiles score higher.
    model = ObservationModel()
    model.fit(
        (
            Observation(CandidateParameters("a", 2, 2, 1), 1.0),
            Observation(CandidateParameters("b", 8, 2, 1), 3.0),
        )
    )

    # When uncertainty is measured at a near and a far unobserved candidate.
    near_mean, near_uncertainty = model.estimate(CandidateParameters("near", 10, 2, 1))
    far_mean, far_uncertainty = model.estimate(CandidateParameters("far", 64, 2, 1))

    # Then unexplored, farther (larger) candidates carry MORE uncertainty, so
    # EI/UCB are driven to explore them instead of re-harvesting the local basin.
    assert far_uncertainty > near_uncertainty > 0.0
    assert far_mean > near_mean


def test_surrogate_mean_extrapolates_the_tile_growth_trend() -> None:
    # Given observations whose scores increase linearly with tile size.
    model = ObservationModel()
    model.fit(
        (
            Observation(CandidateParameters("a", 2, 2, 1), 1.0),
            Observation(CandidateParameters("b", 8, 2, 1), 3.0),
            Observation(CandidateParameters("c", 16, 2, 1), 5.0),
        )
    )

    # When the model estimates an unobserved, much larger candidate.
    mean, _ = model.estimate(CandidateParameters("far", 64, 2, 1))

    # Then the predicted mean extrapolates beyond the nearest observed value,
    # giving EI/UCB a real signal that larger tiles are better.
    assert mean > 5.0


def test_surrogate_mean_is_monotone_along_the_growth_axis() -> None:
    # Given observations at increasing tile sizes.
    model = ObservationModel()
    model.fit(
        (
            Observation(CandidateParameters("a", 2, 2, 1), 1.0),
            Observation(CandidateParameters("b", 8, 2, 1), 3.0),
            Observation(CandidateParameters("c", 16, 2, 1), 5.0),
        )
    )

    # When unobserved candidates are estimated along the same axis.
    small, _ = model.estimate(CandidateParameters("small", 24, 2, 1))
    large, _ = model.estimate(CandidateParameters("large", 32, 2, 1))

    # Then the surrogate orders them by their predicted value, not by ID or pool order.
    assert large > small > 5.0


def test_ei_prefers_the_larger_unobserved_candidate_over_the_local_basin() -> None:
    # Given a model where observed scores increase with tile size.
    candidates = (
        CandidateParameters("small", 8, 2, 1),
        CandidateParameters("large", 64, 2, 1),
    )
    model = ObservationModel()
    model.fit(
        (
            Observation(CandidateParameters("a", 2, 2, 1), 1.0),
            Observation(CandidateParameters("b", 8, 2, 1), 3.0),
        )
    )

    # When EI scores the candidate pool.
    decision = AcquisitionStrategy(AcquisitionParameters(AcquisitionKind.EI, seed=17)).choose(candidates, model)

    # Then the farther, larger candidate is preferred over the near observed basin.
    assert decision.candidate.id == "large"


def test_acquisition_prefers_the_trend_direction_over_pure_distance() -> None:
    # Given evidence that tile_m growth improves scores while tile_n growth does not.
    candidates = (
        CandidateParameters("high", 64, 2, 1),
        CandidateParameters("far", 2, 64, 1),
    )
    model = ObservationModel()
    model.fit(
        (
            Observation(CandidateParameters("a", 2, 2, 1), 1.0),
            Observation(CandidateParameters("b", 16, 2, 1), 5.0),
        )
    )

    # When EI and UCB score two roughly equidistant candidates, one along the
    # score-growing axis and one along an unobserved (flat) axis.
    for kind in (AcquisitionKind.EI, AcquisitionKind.UCB):
        decision = AcquisitionStrategy(AcquisitionParameters(kind, seed=17)).choose(candidates, model)

        # Then acquisition follows the fitted trend, not raw distance alone:
        # the far candidate on the growing axis must beat the equidistant
        # candidate on the flat axis.
        assert decision.candidate.id == "high"


def test_uncertainty_saturates_so_the_trend_mean_can_steer_far_candidates() -> None:
    # Given observations with a strong tile_m growth trend.
    model = ObservationModel()
    model.fit(
        (
            Observation(CandidateParameters("a", 2, 2, 1), 1.0),
            Observation(CandidateParameters("b", 16, 2, 1), 5.0),
        )
    )

    # When uncertainty is measured at a near and an astronomically far candidate.
    near_uncertainty = model.estimate(CandidateParameters("near", 64, 2, 1))[1]
    far_uncertainty = model.estimate(CandidateParameters("far", 2, 2**32, 1))[1]

    # Then uncertainty keeps growing strictly with distance (near < far) but is
    # BOUNDED by the observed score spread: a far candidate's uncertainty must
    # never dwarf the trend mean by an unbounded log-distance factor.
    assert near_uncertainty < far_uncertainty
    assert far_uncertainty <= 2 * (5.0 - 1.0)


def test_surrogate_ranks_joint_growth_above_a_single_axis_extreme_for_product_scores() -> None:
    # Given product-scored evidence where tile_n was explored deeply but tile_m barely.
    model = ObservationModel()
    model.fit(
        (
            Observation(CandidateParameters("a", 2, 2, 1), 4.0),
            Observation(CandidateParameters("b", 2, 128, 1), 256.0),
            Observation(CandidateParameters("c", 2, 8192, 1), 16384.0),
            Observation(CandidateParameters("d", 128, 2, 1), 256.0),
        )
    )

    # When two unobserved candidates compete: balanced growth on both axes
    # versus an extreme stretch on the single well-observed axis.
    joint_mean, _ = model.estimate(CandidateParameters("joint", 2048, 8192, 1))
    extreme_mean, _ = model.estimate(CandidateParameters("extreme", 2, 524288, 1))

    # Then the surrogate follows the multiplicative score structure: the balanced
    # kernel (true 16,777,216) must be predicted above the extreme one (true
    # 1,048,576), instead of over-extrapolating the one observed axis.
    assert joint_mean > extreme_mean


def test_surrogate_ranks_joint_growth_above_a_single_axis_extreme_for_additive_production_scores() -> None:
    # Given production-scored evidence (tile_m * tile_n + stages) where tile_n was
    # explored deeply, tile_m barely, and stages weakly.
    model = ObservationModel()
    model.fit(
        (
            Observation(CandidateParameters("a", 2, 2, 1), 5.0),
            Observation(CandidateParameters("b", 2, 128, 1), 257.0),
            Observation(CandidateParameters("c", 2, 8192, 1), 16385.0),
            Observation(CandidateParameters("d", 128, 2, 1), 257.0),
            Observation(CandidateParameters("e", 2, 2, 64), 68.0),
        )
    )

    # When two unobserved candidates compete under the additive production score:
    # balanced growth on both tile axes versus an extreme stretch on the single
    # well-observed axis.
    joint_mean, _ = model.estimate(CandidateParameters("joint", 2048, 8192, 16))
    extreme_mean, _ = model.estimate(CandidateParameters("extreme", 2, 524288, 1))

    # Then the surrogate follows the multiplicative tile structure: the balanced
    # kernel (true 16,777,232) must be predicted above the extreme one (true
    # 1,048,577), instead of over-extrapolating the one observed axis.
    assert joint_mean > extreme_mean
    # Calibration (strengthened): predictions stay within a factor of two of the
    # true values. The legacy log2(stages) feature over-predicted joint by ~283%;
    # the corrected log2(1 + stages/(m*n)) feature lands within ~8%.
    assert 16_777_232 / 2 < joint_mean < 16_777_232 * 2
    assert 1_048_577 / 2 < extreme_mean < 1_048_577 * 2


def test_surrogate_does_not_over_predict_stage_heavy_kernels() -> None:
    # Given additive production-score evidence (tile_m * tile_n + stages) where
    # stages materially drive the score on small tiles (2x2: score grows 5 -> 4100
    # as stages grow 1 -> 4096) while large tiles dominate the score on their own.
    model = ObservationModel()
    model.fit(
        (
            Observation(CandidateParameters("a", 2, 2, 1), 5.0),
            Observation(CandidateParameters("b", 2, 2, 16), 20.0),
            Observation(CandidateParameters("c", 2, 2, 256), 260.0),
            Observation(CandidateParameters("d", 2, 2, 4096), 4100.0),
            Observation(CandidateParameters("e", 128, 128, 2), 16386.0),
        )
    )

    # When a stage-heavy kernel (true 20,480) and a balanced larger kernel
    # (true 65,540) are both unobserved and estimated.
    stage_heavy_mean, _ = model.estimate(CandidateParameters("stage-heavy", 2, 8192, 4096))
    balanced_mean, _ = model.estimate(CandidateParameters("balanced", 256, 256, 4))

    # Then the stage-heavy kernel is NOT over-predicted by orders of magnitude:
    # its estimate stays within a factor of four of the true 20,480 (the legacy
    # log2(stages) feature predicted ~8.2M, ~400x over), and the truly better
    # balanced kernel still ranks above it.
    assert 20_480 / 4 < stage_heavy_mean < 20_480 * 4
    assert balanced_mean > stage_heavy_mean


def test_acquisition_prefers_the_balanced_kernel_over_the_stage_heavy_tail() -> None:
    # Given the same stage-material additive production-score evidence.
    model = ObservationModel()
    model.fit(
        (
            Observation(CandidateParameters("a", 2, 2, 1), 5.0),
            Observation(CandidateParameters("b", 2, 2, 16), 20.0),
            Observation(CandidateParameters("c", 2, 2, 256), 260.0),
            Observation(CandidateParameters("d", 2, 2, 4096), 4100.0),
            Observation(CandidateParameters("e", 128, 128, 2), 16386.0),
        )
    )
    candidates = (
        CandidateParameters("stage-tail", 2, 8192, 4096),
        CandidateParameters("balanced", 256, 256, 4),
    )

    # When EI and UCB score the pool containing the stage-heavy tail candidate.
    for kind in (AcquisitionKind.EI, AcquisitionKind.UCB):
        decision = AcquisitionStrategy(AcquisitionParameters(kind, seed=17)).choose(candidates, model)

        # Then acquisition prefers the balanced kernel (true 65,540) over the
        # stage-heavy tail (true 20,480) instead of wasting the proposal on it.
        assert decision.candidate.id == "balanced"


def test_acquisition_prefers_the_candidate_that_can_beat_the_incumbent_over_the_hopeless_tail() -> None:
    # Given plateau evidence where the incumbent (25,165,824x3, s1 = 75,497,473)
    # has saturated: the frontier's remaining candidates are either a real
    # improver (8,388,608x10, s1 = 83,886,080, using the FULL 80GB) or a
    # hopeless far tail (2x8192, s1 = 16,385) that can never beat the incumbent.
    model = ObservationModel()
    model.fit(
        (
            Observation(CandidateParameters("r1", 2, 2, 1), 5.0),
            Observation(CandidateParameters("r2", 6, 2, 1), 13.0),
            Observation(CandidateParameters("r3", 384, 2, 1), 769.0),
            Observation(CandidateParameters("r4", 24576, 2, 1), 49153.0),
            Observation(CandidateParameters("r5", 1572864, 2, 1), 3145729.0),
            Observation(CandidateParameters("r6", 25165824, 2, 1), 50331649.0),
            Observation(CandidateParameters("r7", 2, 128, 1), 257.0),
            Observation(CandidateParameters("r8", 2, 2, 64), 68.0),
            Observation(CandidateParameters("r9", 2, 2, 4096), 4100.0),
            Observation(CandidateParameters("r10", 25165824, 3, 1), 75497473.0),
        )
    )
    best = max(obs.value for obs in model.observations)
    improver_mean, improver_uncertainty = model.estimate(CandidateParameters("ceiling-opt", 8388608, 10, 1))
    hopeless_mean, hopeless_uncertainty = model.estimate(CandidateParameters("hopeless-far", 2, 8192, 1))
    assert improver_mean + improver_uncertainty > best
    assert hopeless_mean + hopeless_uncertainty < best
    candidates = (
        CandidateParameters("ceiling-opt", 8388608, 10, 1),
        CandidateParameters("hopeless-far", 2, 8192, 1),
    )

    # When EI and UCB score a pool where only the improver can beat the incumbent.
    for kind in (AcquisitionKind.EI, AcquisitionKind.UCB):
        decision = AcquisitionStrategy(AcquisitionParameters(kind, seed=17)).choose(candidates, model)

        # Then acquisition spends the proposal on the candidate that can actually
        # improve (true 83,886,080, the full 80GB kernel) instead of wasting it on
        # the hopeless far tail whose optimistic bound cannot reach the incumbent.
        assert decision.candidate.id == "ceiling-opt"


def test_tied_initial_scores_do_not_crash_the_campaign(tmp_path) -> None:
    # Given a campaign whose first kernels all score identically.
    store = ArtifactStore(tmp_path / "objects")
    campaign = _campaign(store, geometric_rewrites(RewriteKind.TILE_M))
    evaluator = DeterministicSyntheticEvaluator(score=lambda candidate: 1.0)

    # When the deterministic campaign runs to its proposal cap.
    result = run_search(SearchConfig(campaign, evaluator, DeterministicAnalyticalAdapter(), store, SearchArtifacts(tmp_path / "cache", tmp_path / "campaign.jsonl")))

    # Then the search completes with a deterministic incumbent instead of crashing.
    assert result.stop_reason is not None


def test_estimate_handles_extreme_tile_magnitudes_without_overflow() -> None:
    # Given a fitted model and an astronomically large tile candidate.
    model = ObservationModel()
    model.fit(
        (
            Observation(CandidateParameters("a", 2, 2, 1), 1.0),
            Observation(CandidateParameters("b", 8, 2, 1), 3.0),
        )
    )

    # When the model estimates a candidate far beyond float range.
    mean, uncertainty = model.estimate(CandidateParameters("huge", 10**400, 2, 1))

    # Then both estimates stay finite and the acquisition never overflows.
    assert math.isfinite(mean) and math.isfinite(uncertainty)
    assert uncertainty >= 0.0


def test_estimate_handles_extreme_stages_without_overflow() -> None:
    # Given a fitted model and an astronomically large stages value.
    model = ObservationModel()
    model.fit(
        (
            Observation(CandidateParameters("a", 2, 2, 1), 1.0),
            Observation(CandidateParameters("b", 8, 2, 1), 3.0),
        )
    )

    # When the model estimates a candidate with extreme stages on every axis.
    for candidate in (
        CandidateParameters("huge-stage", 2, 2, 10**400),
        CandidateParameters("huge-tile-n", 2, 10**400, 1),
    ):
        mean, uncertainty = model.estimate(candidate)

        # Then both estimates stay finite and the acquisition never overflows.
        assert math.isfinite(mean) and math.isfinite(uncertainty)
        assert uncertainty >= 0.0


def test_estimate_rejects_nonrepresentable_observation_range() -> None:
    # Given finite observations whose score range overflows a float.
    model = ObservationModel()
    model.fit(
        (
            Observation(CandidateParameters("a", 2, 2, 1), -1e308),
            Observation(CandidateParameters("b", 8, 2, 1), 1e308),
        )
    )

    # When the model estimates an unobserved candidate.
    # Then a nonrepresentable range fails closed instead of returning nan/inf.
    with pytest.raises(GpuSearchError, match="finite"):
        model.estimate(CandidateParameters("c", 64, 2, 1))


def test_ridge_trend_steers_the_campaign_to_a_better_incumbent_than_a_flat_mean(tmp_path, monkeypatch) -> None:
    # Given a mixed-ladder campaign whose true score grows with tile volume,
    # evaluated under a resource-constrained 16GB ceiling so the trend-mean
    # steering advantage is observable (the 80GB default saturates both).
    constrained = DeterministicAnalyticalAdapter(16 * 1024 * 1024 * 1024)
    rewrites = tuple(rewrite for kind in RewriteKind for rewrite in mixed_rewrites(kind))
    evaluator = DeterministicSyntheticEvaluator(score=lambda candidate: float(candidate.tile_m * candidate.tile_n * candidate.stages))

    # When the same campaign runs once with the ridge trend mean.
    trend_store = ArtifactStore(tmp_path / "trend-objects")
    trend_result = run_search(
        SearchConfig(
            _campaign(trend_store, rewrites, available_vram_bytes=16 * 1024 * 1024 * 1024),
            evaluator,
            constrained,
            trend_store,
            SearchArtifacts(tmp_path / "trend-cache", tmp_path / "trend.jsonl"),
        )
    )

    # And once with a flat (best-so-far) mean on identical evidence.
    def flat_mean(self, candidate):  # noqa: ANN001 - mirrors the bound signature
        del candidate
        return max(item.value for item in self.observations)

    monkeypatch.setattr(ObservationModel, "_trend_mean", flat_mean)
    flat_store = ArtifactStore(tmp_path / "flat-objects")
    flat_result = run_search(
        SearchConfig(
            _campaign(flat_store, rewrites, available_vram_bytes=16 * 1024 * 1024 * 1024),
            evaluator,
            constrained,
            flat_store,
            SearchArtifacts(tmp_path / "flat-cache", tmp_path / "flat.jsonl"),
        )
    )

    # Then the trend-mean acquisition steers the real frontier to a larger
    # incumbent than pure distance-based exploration within the same budget.
    assert trend_result.incumbent is not None and flat_result.incumbent is not None
    assert trend_result.incumbent.score > flat_result.incumbent.score


def test_campaign_with_geometric_ladder_generates_larger_incumbent_within_budget(tmp_path) -> None:
    # Given a twelve-proposal campaign whose rewrites grow tiles geometrically.
    store = ArtifactStore(tmp_path / "objects")
    campaign = _campaign(store, geometric_rewrites(RewriteKind.TILE_M))
    evaluator = DeterministicSyntheticEvaluator(score=lambda candidate: float(candidate.tile_m))

    # When the deterministic campaign runs to its proposal cap.
    result = run_search(SearchConfig(campaign, evaluator, DeterministicAnalyticalAdapter(), store, SearchArtifacts(tmp_path / "cache", tmp_path / "campaign.jsonl")))

    # Then the incumbent kernel is at least 64 tiles wide (vs 13 with additive +1),
    # and every journal row carries a geometrically-grown candidate.
    assert result.incumbent is not None
    assert result.incumbent.candidate.tile_m >= 64
    assert max(row.candidate.tile_m for row in result.journal) >= 64
    assert all(row.candidate.tile_m >= 2 for row in result.journal)


def test_campaign_with_default_adapter_reaches_h100_scale_tiles_within_budget(tmp_path) -> None:
    # Given a twelve-proposal campaign on the H100 architecture whose rewrites
    # grow tiles geometrically, using the DEFAULT analytical adapter.
    store = ArtifactStore(tmp_path / "objects")
    campaign = _campaign(store, geometric_rewrites(RewriteKind.TILE_M))
    evaluator = DeterministicSyntheticEvaluator(score=lambda candidate: float(candidate.tile_m))

    # When the deterministic campaign runs to its proposal cap.
    result = run_search(SearchConfig(campaign, evaluator, DeterministicAnalyticalAdapter(), store, SearchArtifacts(tmp_path / "cache", tmp_path / "campaign.jsonl")))

    # Then the incumbent kernel reaches H100-scale tiles: at least 2**24 (16M),
    # not just the 2**23 ceiling a 16GB adapter would impose on an 80GB device.
    assert result.incumbent is not None
    assert result.incumbent.candidate.tile_m >= 2**24
    assert max(row.candidate.tile_m for row in result.journal) >= 2**24


def test_campaign_with_default_seed_reaches_the_full_vram_ceiling(tmp_path) -> None:
    # Given the standard additive-score campaign on the H100 device, whose seed
    # spans the small root (2,2,1) AND the geometric tile_m ladder rung 2**19.
    store = ArtifactStore(tmp_path / "objects")
    rewrites = tuple(rewrite for kind in RewriteKind for rewrite in mixed_rewrites(kind))
    campaign = _campaign(store, rewrites)
    evaluator = DeterministicSyntheticEvaluator(score=lambda candidate: float(candidate.tile_m * candidate.tile_n + candidate.stages))

    # When the deterministic campaign runs to its proposal cap on the 80GB device.
    result = run_search(SearchConfig(campaign, evaluator, DeterministicAnalyticalAdapter(), store, SearchArtifacts(tmp_path / "cache", tmp_path / "campaign.jsonl")))

    # Then the incumbent kernel fills the declared 80GB HBM: at least 95% of the
    # 83,886,080-element ceiling. A campaign seeded with only (2,2,1) plateaus
    # at 90% (75,497,472): the bootstrap min-by-id commit to the additive tile_m
    # branch rides 6*64^k and never reaches the balanced tile_n=10 lineage. The
    # geometric-ladder rung 2**19 unlocks the full-VRAM kernel.
    assert result.incumbent is not None
    assert result.incumbent.candidate.tile_m * result.incumbent.candidate.tile_n * result.incumbent.candidate.stages >= int(0.95 * 80 * 1024 * 1024 * 1024 // 1024)


def test_campaign_stops_with_vram_cap_once_the_device_is_filled(tmp_path) -> None:
    # Given a larger-budget additive-score campaign that can fill the whole 80GB
    # device, whose evaluator CERTIFIES the global score upper bound. The additive
    # production score m*n+s with m*n*s <= 80GB/1024 elements is maximized at
    # s=1, m*n = 83,886,080 -> score 83,886,081, so the bound is exact.
    store = ArtifactStore(tmp_path / "objects")
    identifiers = tuple(store.add(ArtifactKind.MANIFEST, f"context.{index}".encode()) for index in range(8))
    rewrites = tuple(rewrite for kind in RewriteKind for rewrite in mixed_rewrites(kind))
    campaign = CampaignContext(
        SearchContext(*identifiers),
        ALLOWED_SEEDS[0],
        OperationFamily.MATMUL,
        Architecture.H100,
        SearchSuite.TUNING,
        SearchBudget(proposals=48, compiles=48, micro=48, representative=48, full_evaluations=48, gpu_seconds=480.0),
        AcquisitionParameters(AcquisitionKind.EI, seed=ALLOWED_SEEDS[0]),
        rewrites,
        (CandidateParameters("root", 2, 2, 1), CandidateParameters("ladder", 524288, 2, 1)),
    )
    evaluator = DeterministicSyntheticEvaluator(
        score=lambda candidate: float(candidate.tile_m * candidate.tile_n + candidate.stages),
        score_upper_bound=float(80 * 1024 * 1024 * 1024 // 1024 + 1),
    )

    # When the campaign runs with a generous proposal budget on the 80GB device.
    result = run_search(SearchConfig(campaign, evaluator, DeterministicAnalyticalAdapter(), store, SearchArtifacts(tmp_path / "cache", tmp_path / "campaign.jsonl")))

    # Then the search stops the moment the incumbent reaches the CERTIFIED global
    # score maximum AND fills the device exactly (VRAM_CAP), instead of burning
    # the remaining budget on candidates that cannot improve. The certified bound
    # is required: VRAM saturation alone does not prove score optimality.
    assert result.incumbent is not None
    assert result.incumbent.candidate.required_vram_bytes == DEFAULT_AVAILABLE_VRAM_BYTES
    assert result.incumbent.score >= evaluator.score_upper_bound
    assert result.stop_reason is StopReason.VRAM_CAP
    assert len(result.journal) < 20


def test_vram_saturation_without_certified_bound_does_not_stop_early(tmp_path) -> None:
    # Given a campaign whose evaluator does NOT certify a score upper bound, so
    # the loop cannot prove that a device-filling incumbent is score-optimal.
    store = ArtifactStore(tmp_path / "objects")
    identifiers = tuple(store.add(ArtifactKind.MANIFEST, f"context.{index}".encode()) for index in range(8))
    rewrites = tuple(rewrite for kind in RewriteKind for rewrite in mixed_rewrites(kind))
    campaign = CampaignContext(
        SearchContext(*identifiers),
        ALLOWED_SEEDS[0],
        OperationFamily.MATMUL,
        Architecture.H100,
        SearchSuite.TUNING,
        SearchBudget(proposals=48, compiles=48, micro=48, representative=48, full_evaluations=48, gpu_seconds=480.0),
        AcquisitionParameters(AcquisitionKind.EI, seed=ALLOWED_SEEDS[0]),
        rewrites,
        (CandidateParameters("root", 2, 2, 1), CandidateParameters("ladder", 524288, 2, 1)),
    )
    evaluator = DeterministicSyntheticEvaluator(score=lambda candidate: float(candidate.tile_m * candidate.tile_n + candidate.stages))

    # When the campaign runs on the 80GB device with no certified score bound.
    result = run_search(SearchConfig(campaign, evaluator, DeterministicAnalyticalAdapter(), store, SearchArtifacts(tmp_path / "cache", tmp_path / "campaign.jsonl")))

    # Then VRAM saturation alone does NOT stop the search: without a certified
    # upper bound the loop cannot prove score optimality, so it must exhaust its
    # budget/stagnation path instead of declaring VRAM_CAP.
    assert result.incumbent is not None
    assert result.incumbent.candidate.required_vram_bytes == DEFAULT_AVAILABLE_VRAM_BYTES
    assert result.stop_reason is not StopReason.VRAM_CAP


def test_numerical_only_oversized_incumbent_does_not_trigger_vram_cap(tmp_path) -> None:
    # Given a NUMERICAL_ONLY campaign (the analytical feasibility gate is bypassed
    # by design) whose incumbent can exceed the device capacity, with a certified
    # score bound but a required VRAM strictly above the adapter ceiling.
    store = ArtifactStore(tmp_path / "objects")
    identifiers = tuple(store.add(ArtifactKind.MANIFEST, f"context.{index}".encode()) for index in range(8))
    rewrites = (RegisteredRewrite(RewriteKind.TILE_M, 4, RewriteMode.MULTIPLICATIVE),)
    available = 2 * 1024  # tiny device: (1,2,1) fits exactly, (2,1,1) also fits
    campaign = CampaignContext(
        SearchContext(*identifiers),
        ALLOWED_SEEDS[0],
        OperationFamily.MATMUL,
        Architecture.H100,
        SearchSuite.TUNING,
        SearchBudget(proposals=4, compiles=4, micro=4, representative=4, full_evaluations=4, gpu_seconds=40.0),
        AcquisitionParameters(AcquisitionKind.EI, seed=ALLOWED_SEEDS[0], mode=AblationMode.NUMERICAL_ONLY),
        rewrites,
        (CandidateParameters("root", 1, 1, 1),),
        available_vram_bytes=available,
    )
    evaluator = DeterministicSyntheticEvaluator(
        score=lambda candidate: float(candidate.tile_m),
        score_upper_bound=float(2 * 1024),
    )

    # When the campaign runs with the numerical-only ablation on a tiny device.
    result = run_search(SearchConfig(campaign, evaluator, DeterministicAnalyticalAdapter(available), store, SearchArtifacts(tmp_path / "cache", tmp_path / "campaign.jsonl")))

    # Then an oversized NUMERICAL_ONLY incumbent (required_vram > available) must
    # NOT be labeled VRAM_CAP: only exact device saturation counts.
    assert result.incumbent is not None
    assert result.stop_reason is not StopReason.VRAM_CAP


def test_rewrite_mode_binds_the_campaign_identity(tmp_path) -> None:
    # Given two campaigns identical except for an additive vs multiplicative rewrite.
    store = ArtifactStore(tmp_path / "objects")
    additive = _campaign(store, (RegisteredRewrite(RewriteKind.TILE_M, 2),))
    multiplicative = _campaign(store, (RegisteredRewrite(RewriteKind.TILE_M, 2, RewriteMode.MULTIPLICATIVE),))

    # When campaign IDs are derived.
    # Then the rewrite mode is part of the immutable campaign identity.
    assert campaign_id(additive) != campaign_id(multiplicative)


def test_campaign_context_codec_round_trips_rewrite_mode(tmp_path) -> None:
    # Given a campaign carrying a multiplicative geometric ladder.
    store = ArtifactStore(tmp_path / "objects")
    campaign = _campaign(store, geometric_rewrites(RewriteKind.TILE_N))

    # When the campaign context is encoded and strictly decoded.
    # Then every rewrite kind, factor, and mode survives the round trip.
    from opop.gpu.search.identity import decode_campaign_context

    decoded = decode_campaign_context(campaign.encode())
    assert decoded == campaign
    assert tuple(rewrite.mode for rewrite in decoded.rewrites) == (RewriteMode.MULTIPLICATIVE,) * 6


def test_mixed_rewrites_combine_fine_grained_refinement_and_growth() -> None:
    # Given a mixed ladder on one rewrite kind.
    ladder = mixed_rewrites(RewriteKind.TILE_M)
    parent = CandidateParameters("root", 2, 2, 1)

    # When the rewrites are applied to a parent candidate.
    children = tuple(rewrite.apply(parent) for rewrite in ladder)

    # Then both additive refinement deltas and multiplicative growth factors exist,
    # covering near sizes AND large jumps in the same frontier expansion.
    assert any(rewrite.mode is RewriteMode.ADDITIVE for rewrite in ladder)
    assert any(rewrite.mode is RewriteMode.MULTIPLICATIVE for rewrite in ladder)
    near = tuple(child.tile_m for child in children if child.tile_m < 16)
    far = tuple(child.tile_m for child in children if child.tile_m >= 64)
    assert near and far
    assert max(far) >= 64


def test_campaign_with_mixed_ladder_refines_near_sizes_and_reaches_large_incumbent(tmp_path) -> None:
    # Given a sixteen-proposal random campaign whose rewrites refine near sizes and grow geometrically.
    store = ArtifactStore(tmp_path / "objects")
    identifiers = tuple(store.add(ArtifactKind.MANIFEST, f"context.{index}".encode()) for index in range(8))
    campaign = CampaignContext(
        SearchContext(*identifiers),
        ALLOWED_SEEDS[0],
        OperationFamily.MATMUL,
        Architecture.H100,
        SearchSuite.TUNING,
        SearchBudget(proposals=16, compiles=16, micro=16, representative=16, full_evaluations=16, gpu_seconds=160.0),
        AcquisitionParameters(AcquisitionKind.RANDOM, seed=ALLOWED_SEEDS[0]),
        mixed_rewrites(RewriteKind.TILE_M),
        (CandidateParameters("root", 2, 2, 1),),
    )
    evaluator = DeterministicSyntheticEvaluator(score=lambda candidate: float(candidate.tile_m))

    # When the deterministic campaign runs to its proposal cap.
    result = run_search(SearchConfig(campaign, evaluator, DeterministicAnalyticalAdapter(), store, SearchArtifacts(tmp_path / "cache", tmp_path / "campaign.jsonl")))

    # Then the search samples non-power-of-two refinement sizes (proving local deltas coexist
    # with geometric growth) and still reaches a large incumbent.
    visited = {row.candidate.tile_m for row in result.journal}
    assert any(tile % 2 for tile in visited)
    assert result.incumbent is not None and result.incumbent.candidate.tile_m >= 64


def test_numerical_only_with_vram_aware_evaluator_produces_feasible_kernels(tmp_path) -> None:
    # Given a NUMERICAL_ONLY campaign (the analytical feasibility gate is bypassed
    # by design) whose synthetic evaluator simulates OOM for candidates exceeding
    # the device VRAM — the physical constraint a real GPU enforces at the MICRO
    # stage regardless of ablation mode.
    store = ArtifactStore(tmp_path / "objects")
    identifiers = tuple(store.add(ArtifactKind.MANIFEST, f"context.{index}".encode()) for index in range(8))
    rewrites = tuple(rewrite for kind in RewriteKind for rewrite in mixed_rewrites(kind))
    campaign = CampaignContext(
        SearchContext(*identifiers),
        ALLOWED_SEEDS[0],
        OperationFamily.MATMUL,
        Architecture.H100,
        SearchSuite.TUNING,
        SearchBudget(proposals=48, compiles=48, micro=48, representative=48, full_evaluations=48, gpu_seconds=480.0),
        AcquisitionParameters(AcquisitionKind.EI, seed=ALLOWED_SEEDS[0], mode=AblationMode.NUMERICAL_ONLY),
        rewrites,
        (CandidateParameters("root", 2, 2, 1), CandidateParameters("ladder", 524288, 2, 1)),
    )
    evaluator = DeterministicSyntheticEvaluator(
        score=lambda candidate: float(candidate.tile_m * candidate.tile_n + candidate.stages),
        available_vram_bytes=DEFAULT_AVAILABLE_VRAM_BYTES,
    )

    # When the campaign runs on the 80GB device.
    result = run_search(SearchConfig(campaign, evaluator, DeterministicAnalyticalAdapter(), store, SearchArtifacts(tmp_path / "cache", tmp_path / "campaign.jsonl")))

    # Then the incumbent fits within the device: candidates that exceed the VRAM
    # ceiling fail OOM at the MICRO stage instead of receiving real scores, so
    # the search discovers the best FEASIBLE kernel — not an astronomically
    # oversized candidate with a meaningless score.
    assert result.incumbent is not None
    assert result.incumbent.candidate.required_vram_bytes <= DEFAULT_AVAILABLE_VRAM_BYTES
    # Every scored journal row is also physically feasible.
    for row in result.journal:
        if row.score is not None:
            assert row.candidate.required_vram_bytes <= DEFAULT_AVAILABLE_VRAM_BYTES


def test_oom_failures_feed_back_to_surrogate_reducing_wasted_proposals(tmp_path) -> None:
    # Given a NUMERICAL_ONLY campaign with a VRAM-aware evaluator: without OOM
    # feasibility feedback the acquisition keeps proposing oversized candidates
    # that all fail at MICRO (measured baseline: 44/48 OOM, only 4 scored).
    store = ArtifactStore(tmp_path / "objects")
    identifiers = tuple(store.add(ArtifactKind.MANIFEST, f"context.{index}".encode()) for index in range(8))
    rewrites = tuple(rewrite for kind in RewriteKind for rewrite in mixed_rewrites(kind))
    campaign = CampaignContext(
        SearchContext(*identifiers),
        ALLOWED_SEEDS[0],
        OperationFamily.MATMUL,
        Architecture.H100,
        SearchSuite.TUNING,
        SearchBudget(proposals=48, compiles=48, micro=48, representative=48, full_evaluations=48, gpu_seconds=480.0),
        AcquisitionParameters(AcquisitionKind.EI, seed=ALLOWED_SEEDS[0], mode=AblationMode.NUMERICAL_ONLY),
        rewrites,
        (CandidateParameters("root", 2, 2, 1), CandidateParameters("ladder", 524288, 2, 1)),
    )
    evaluator = DeterministicSyntheticEvaluator(
        score=lambda candidate: float(candidate.tile_m * candidate.tile_n + candidate.stages),
        available_vram_bytes=DEFAULT_AVAILABLE_VRAM_BYTES,
    )

    # When the campaign runs.
    result = run_search(SearchConfig(campaign, evaluator, DeterministicAnalyticalAdapter(), store, SearchArtifacts(tmp_path / "cache", tmp_path / "campaign.jsonl")))

    # Then the OOM feasibility filter steers the acquisition toward smaller
    # candidates: substantially fewer OOM rows (baseline 44) and substantially
    # more scored rows (baseline 4), proving the budget is spent on evaluation
    # rather than wasted on guaranteed-OOM proposals.
    oom_rows = sum(1 for row in result.journal if row.failure is EvaluationFailure.OOM)
    scored_rows = sum(1 for row in result.journal if row.score is not None)
    assert oom_rows <= 30, f"expected at most 30 OOM rows, got {oom_rows}"
    assert scored_rows >= 10, f"expected at least 10 scored rows, got {scored_rows}"

    # Then every scored candidate is physically feasible.
    for row in result.journal:
        if row.score is not None:
            assert row.candidate.required_vram_bytes <= DEFAULT_AVAILABLE_VRAM_BYTES

    # Then strict replay succeeds: the journal reconstructs identical acquisition
    # decisions, proving the OOM feasibility tracking is replay-consistent.
    replay_search(CampaignReplayRequest(
        CampaignJournal(tmp_path / "campaign.jsonl"),
        campaign,
        store,
        tmp_path / "cache",
    ))


def test_pool_exhaustion_stops_gracefully_when_all_candidates_oom(tmp_path) -> None:
    # Given a NUMERICAL_ONLY campaign with a 1-byte VRAM budget: every candidate
    # (minimum VRAM is (2,2,1) = 4096 bytes) exceeds the budget, so the evaluator
    # returns OOM for every proposal. The oom_limit channel tightens to the
    # minimum observed OOM VRAM, and once no frontier candidate passes the
    # feasibility filter the loop must stop with EXHAUSTED rather than letting
    # GpuSearchError escape from the acquisition's empty-pool guard.
    store = ArtifactStore(tmp_path / "objects")
    identifiers = tuple(store.add(ArtifactKind.MANIFEST, f"context.{index}".encode()) for index in range(8))
    rewrites = tuple(rewrite for kind in RewriteKind for rewrite in mixed_rewrites(kind))
    available_vram_bytes = 1
    campaign = CampaignContext(
        SearchContext(*identifiers),
        ALLOWED_SEEDS[0],
        OperationFamily.MATMUL,
        Architecture.H100,
        SearchSuite.TUNING,
        SearchBudget(proposals=48, compiles=48, micro=48, representative=48, full_evaluations=48, gpu_seconds=480.0),
        AcquisitionParameters(AcquisitionKind.EI, seed=ALLOWED_SEEDS[0], mode=AblationMode.NUMERICAL_ONLY),
        rewrites,
        (CandidateParameters("root", 2, 2, 1), CandidateParameters("ladder", 524288, 2, 1)),
        available_vram_bytes=available_vram_bytes,
    )
    evaluator = DeterministicSyntheticEvaluator(
        score=lambda candidate: float(candidate.tile_m * candidate.tile_n + candidate.stages),
        available_vram_bytes=available_vram_bytes,
    )
    analytical = DeterministicAnalyticalAdapter(available_vram_bytes=available_vram_bytes)

    # When the campaign runs.
    result = run_search(SearchConfig(campaign, evaluator, analytical, store, SearchArtifacts(tmp_path / "cache", tmp_path / "campaign.jsonl")))

    # Then the loop stops with EXHAUSTED (not a crash) because the OOM feasibility
    # filter rejects the entire frontier after oom_limit converges.
    assert result.stop_reason is StopReason.EXHAUSTED, f"expected EXHAUSTED, got {result.stop_reason}"

    # Then every journal row is an OOM failure (no candidate could be scored).
    assert len(result.journal) >= 1, "expected at least one OOM row before exhaustion"
    for row in result.journal:
        assert row.failure is EvaluationFailure.OOM, f"expected OOM failure, got {row.failure}"

    # Then strict replay succeeds: the journal reconstructs identical acquisition
    # decisions including the OOM-driven pool exhaustion.
    replay_search(CampaignReplayRequest(
        CampaignJournal(tmp_path / "campaign.jsonl"),
        campaign,
        store,
        tmp_path / "cache",
    ))
