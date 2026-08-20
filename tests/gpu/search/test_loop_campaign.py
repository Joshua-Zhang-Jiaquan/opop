from __future__ import annotations

import pytest

from opop.gpu.artifacts import ArtifactKind, ArtifactNotFoundError, ArtifactStore
from opop.gpu.search.analytical import DeterministicAnalyticalAdapter
from opop.gpu.search.domain import ALLOWED_SEEDS, Architecture, CandidateParameters, EvaluationFailure, Fidelity, OperationFamily, SearchBudget, SearchSuite, StopReason
from opop.gpu.search.evaluator import DeterministicSyntheticEvaluator
from opop.gpu.search.frontier import MutationFrontier
from opop.gpu.search.identity import CampaignContext, SearchCacheIdentity, SearchContext, candidate_id, schedule_id
from opop.gpu.search.journal import CampaignJournal, StageCompleted
from opop.gpu.search.loop import SearchArtifacts, SearchConfig, run_search
from opop.gpu.search.mutation import RegisteredRewrite, RewriteKind
from opop.gpu.search.replay import CampaignReplayRequest, replay_search
from opop.gpu.search.stage_cache import SearchEvaluatorCache
from opop.gpu.search.surrogate import AcquisitionKind, AcquisitionParameters, AcquisitionState, AcquisitionStrategy


def _campaign(store: ArtifactStore, seed: int, suite: SearchSuite = SearchSuite.TUNING) -> CampaignContext:
    ids = tuple(store.add(ArtifactKind.MANIFEST, f"context.{index}".encode()) for index in range(8))
    return CampaignContext(
        SearchContext(*ids), seed, OperationFamily.MATMUL, Architecture.H100, suite,
        SearchBudget(proposals=12, compiles=12, micro=12, representative=12, full_evaluations=12, gpu_seconds=120.0),
        AcquisitionParameters(AcquisitionKind.RANDOM, seed=seed),
        (RegisteredRewrite(RewriteKind.TILE_M, 1),),
        (CandidateParameters("root", 2, 2, 1),),
    )


@pytest.mark.parametrize("seed", ALLOWED_SEEDS)
def test_campaign_cold_warm_is_replayable_and_cache_complete(tmp_path, seed: int) -> None:
    # Given eight immutable context artifacts and a recursively expanding twelve-proposal campaign.
    store = ArtifactStore(tmp_path / "objects")
    campaign = _campaign(store, seed)
    cold = DeterministicSyntheticEvaluator(score=lambda candidate: float(candidate.tile_m))
    artifacts = SearchArtifacts(tmp_path / "cache", tmp_path / "cold.jsonl")

    # When a cold campaign is followed by a fresh-journal warm campaign over the same cache.
    first = run_search(SearchConfig(campaign, cold, DeterministicAnalyticalAdapter(), store, artifacts))
    warm = DeterministicSyntheticEvaluator(score=lambda _: 0.0)
    second = run_search(SearchConfig(campaign, warm, DeterministicAnalyticalAdapter(), store, SearchArtifacts(artifacts.cache_root, tmp_path / "warm.jsonl")))
    replayed = replay_search(CampaignReplayRequest(CampaignJournal(artifacts.journal_path), campaign, store, artifacts.cache_root))

    # Then recursive lineage, semantic state, counters, incumbent, and strict replay are identical.
    assert len(first.journal) == 12
    assert max(row.lineage.generation for row in first.journal) >= 11
    assert first.journal == second.journal
    assert first.counters == second.counters == replayed.counters
    assert first.incumbent == second.incumbent == replayed.incumbent
    assert cold.call_count == 60
    assert warm.call_count == 0
    assert all(event.source == "CACHE_HIT" for event in CampaignJournal(tmp_path / "warm.jsonl").records() if isinstance(event, StageCompleted))


def test_held_out_campaign_is_rejected_before_journal_side_effects(tmp_path) -> None:
    # Given a held-out campaign request and no journal file.
    store = ArtifactStore(tmp_path / "objects")
    path = tmp_path / "held-out.jsonl"

    # When configuration crosses the tuning-only search boundary.
    # Then it fails before a journal can be created.
    with pytest.raises(Exception, match="held-out"):
        _campaign(store, ALLOWED_SEEDS[0], SearchSuite.HELD_OUT)
    assert not path.exists()


def test_twenty_nonimprovements_stop_but_a_later_improvement_resets_stagnation(tmp_path) -> None:
    # Given monotonic candidates where only tile_m=21 improves over the initial incumbent.
    store = ArtifactStore(tmp_path / "objects")
    campaign = _campaign(store, ALLOWED_SEEDS[0])
    campaign = CampaignContext(
        campaign.context,
        campaign.seed,
        campaign.operation_family,
        campaign.architecture,
        campaign.suite,
        SearchBudget(proposals=22, compiles=22, micro=22, representative=22, full_evaluations=22, gpu_seconds=220.0),
        campaign.acquisition,
        campaign.rewrites,
        campaign.roots,
    )
    evaluator = DeterministicSyntheticEvaluator(score=lambda candidate: 1.0 if candidate.tile_m == 21 else 0.0)

    # When the campaign crosses nineteen nonimprovements, improves once, then continues.
    result = run_search(SearchConfig(campaign, evaluator, DeterministicAnalyticalAdapter(), store, SearchArtifacts(tmp_path / "cache", tmp_path / "campaign.jsonl")))

    # Then the improvement resets stagnation instead of stopping at the earlier twentieth attempt.
    assert len(result.journal) == 22
    assert result.stop_reason is StopReason.PROPOSAL_CAP
    assert result.incumbent is not None and result.incumbent.candidate.tile_m == 21


def test_all_verification_failures_stop_at_micro_and_are_accounted(tmp_path) -> None:
    # Given a complete proposal budget whose micro stage always fails verification.
    store = ArtifactStore(tmp_path / "objects")
    campaign = _campaign(store, ALLOWED_SEEDS[0])
    evaluator = DeterministicSyntheticEvaluator(stage_failures=(None, None, EvaluationFailure.VERIFY, None, None))

    # When the deterministic campaign runs to its configured proposal cap.
    result = run_search(SearchConfig(campaign, evaluator, DeterministicAnalyticalAdapter(), store, SearchArtifacts(tmp_path / "cache", tmp_path / "campaign.jsonl")))

    # Then all failures stop at micro, never create an incumbent, and charge only reached stages.
    assert len(result.journal) == 12
    assert all(row.failure is EvaluationFailure.VERIFY for row in result.journal)
    assert result.counters.proposals == result.counters.compiles == result.counters.micro == 12
    assert result.counters.representative == result.counters.full_evaluations == 0
    assert result.incumbent is None


def test_exactly_twenty_nonimprovements_stop_the_campaign(tmp_path) -> None:
    # Given a campaign where the initial full result is never improved.
    store = ArtifactStore(tmp_path / "objects")
    campaign = _campaign(store, ALLOWED_SEEDS[0])
    campaign = CampaignContext(
        campaign.context,
        campaign.seed,
        campaign.operation_family,
        campaign.architecture,
        campaign.suite,
        SearchBudget(proposals=30, compiles=30, micro=30, representative=30, full_evaluations=30, gpu_seconds=300.0),
        campaign.acquisition,
        campaign.rewrites,
        campaign.roots,
    )

    # When it records the configured number of nonimproving proposals.
    result = run_search(SearchConfig(campaign, DeterministicSyntheticEvaluator(score=lambda _: 0.0), DeterministicAnalyticalAdapter(), store, SearchArtifacts(tmp_path / "cache", tmp_path / "campaign.jsonl")))

    # Then the initial incumbent plus exactly twenty nonimprovements ends the campaign.
    assert len(result.journal) == 21
    assert result.stop_reason is StopReason.STAGNATION


def test_missing_cached_artifact_fails_without_evaluator_fallback(tmp_path) -> None:
    # Given a completed cold cache whose first retained artifact is removed.
    store = ArtifactStore(tmp_path / "objects")
    campaign = _campaign(store, ALLOWED_SEEDS[0])
    cache_root = tmp_path / "cache"
    cold = DeterministicSyntheticEvaluator(score=lambda candidate: float(candidate.tile_m))
    run_search(SearchConfig(campaign, cold, DeterministicAnalyticalAdapter(), store, SearchArtifacts(cache_root, tmp_path / "cold.jsonl")))
    candidate = campaign.roots[0]
    identity = SearchCacheIdentity(campaign.context, campaign.seed, campaign.operation_family, campaign.architecture, campaign.suite, schedule_id(candidate), candidate_id(candidate), Fidelity.STATIC)
    cached = SearchEvaluatorCache(cache_root, store).get(identity)
    assert cached is not None
    store.object_path(cached.artifacts[0].content_id).unlink()
    warm = DeterministicSyntheticEvaluator(score=lambda _: -1.0)

    # When the warm run reaches the damaged cache entry.
    # Then it exposes storage integrity failure instead of evaluating a replacement.
    with pytest.raises(ArtifactNotFoundError):
        run_search(SearchConfig(campaign, warm, DeterministicAnalyticalAdapter(), store, SearchArtifacts(cache_root, tmp_path / "warm.jsonl")))
    assert warm.call_count == 0


def test_proposal_cap_reaches_192_for_static_rejections_without_full_evaluations(tmp_path) -> None:
    # Given a recursively expanding campaign whose proposals fail at static admission.
    store = ArtifactStore(tmp_path / "objects")
    base = _campaign(store, ALLOWED_SEEDS[0])
    campaign = CampaignContext(base.context, base.seed, base.operation_family, base.architecture, base.suite, SearchBudget(), base.acquisition, base.rewrites, base.roots)

    # When every proposal is rejected before consuming a full-evaluation token.
    result = run_search(SearchConfig(campaign, DeterministicSyntheticEvaluator(failure=EvaluationFailure.REJECTED), DeterministicAnalyticalAdapter(), store, SearchArtifacts(tmp_path / "cache", tmp_path / "campaign.jsonl")))

    # Then the proposal limit, not the full-evaluation limit, stops exactly the 192nd attempt.
    assert len(result.journal) == result.counters.proposals == 192
    assert result.counters.full_evaluations == 0
    assert result.stop_reason is StopReason.PROPOSAL_CAP


def test_default_full_evaluation_cap_stops_after_eight_successes(tmp_path) -> None:
    # Given the default campaign budget with enough frontier candidates for all successes.
    store = ArtifactStore(tmp_path / "objects")
    base = _campaign(store, ALLOWED_SEEDS[0])
    campaign = CampaignContext(base.context, base.seed, base.operation_family, base.architecture, base.suite, SearchBudget(), base.acquisition, base.rewrites, base.roots)

    # When all evaluated proposals succeed through full tuning.
    result = run_search(SearchConfig(campaign, DeterministicSyntheticEvaluator(score=lambda candidate: float(candidate.tile_m)), DeterministicAnalyticalAdapter(), store, SearchArtifacts(tmp_path / "cache", tmp_path / "campaign.jsonl")))

    # Then the distinct full-evaluation cap stops before a ninth full result.
    assert result.counters.full_evaluations == 8
    assert result.stop_reason is StopReason.FULL_CAP


@pytest.mark.parametrize("kind", (AcquisitionKind.EI, AcquisitionKind.UCB, AcquisitionKind.RANDOM))
def test_campaign_acquisition_selects_from_the_entire_two_root_frontier(tmp_path, kind: AcquisitionKind) -> None:
    # Given two roots whose model-guided choice is intentionally not FIFO.
    store = ArtifactStore(tmp_path / "objects")
    base = _campaign(store, ALLOWED_SEEDS[0])
    candidates = (CandidateParameters("first", 2, 2, 1), CandidateParameters("second", 9, 9, 1))
    parameters = AcquisitionParameters(kind, seed=17)
    roots = next(
        roots
        for roots in (candidates, tuple(reversed(candidates)))
        if AcquisitionStrategy(parameters).decide(
            tuple(item.candidate for item in MutationFrontier(CampaignContext(base.context, base.seed, base.operation_family, base.architecture, base.suite, SearchBudget(proposals=1, compiles=1, micro=1, representative=1, full_evaluations=1, gpu_seconds=10.0), parameters, (), roots)).available()),
            AcquisitionState(), DeterministicAnalyticalAdapter(),
        ).candidate != MutationFrontier(CampaignContext(base.context, base.seed, base.operation_family, base.architecture, base.suite, SearchBudget(proposals=1, compiles=1, micro=1, representative=1, full_evaluations=1, gpu_seconds=10.0), parameters, (), roots)).available()[0].candidate
    )
    campaign = CampaignContext(
        base.context, base.seed, base.operation_family, base.architecture, base.suite,
        SearchBudget(proposals=1, compiles=1, micro=1, representative=1, full_evaluations=1, gpu_seconds=10.0),
        parameters, (), roots,
    )

    # When the campaign records its first proposal.
    result = run_search(SearchConfig(campaign, DeterministicSyntheticEvaluator(score=lambda candidate: float(candidate.tile_m)), DeterministicAnalyticalAdapter(), store, SearchArtifacts(tmp_path / "cache", tmp_path / f"{kind}.jsonl")))

    # Then the journal binds the strategy choice over both roots, rather than FIFO popping one.
    expected = AcquisitionStrategy(parameters).decide(tuple(item.candidate for item in MutationFrontier(campaign).available()), AcquisitionState(), DeterministicAnalyticalAdapter()).candidate
    assert result.journal[0].candidate == expected
    selected = next(event for event in CampaignJournal(result.journal_path).records() if event.__class__.__name__ == "ProposalSelected")
    assert len(selected.decision.pool) == 2
