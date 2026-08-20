from __future__ import annotations

from dataclasses import replace

import pytest

from opop.gpu.artifacts import ArtifactId, ArtifactKind, ArtifactStore
from opop.gpu.search.domain import (
    ALLOWED_SEEDS,
    Architecture,
    CandidateParameters,
    Fidelity,
    GpuSearchError,
    OperationFamily,
    SearchBudget,
    SearchSuite,
)
from opop.gpu.search.identity import (
    CampaignContext,
    SearchCacheIdentity,
    SearchContext,
    campaign_id,
    candidate_id,
    decode_campaign_context,
    decode_search_cache_identity,
    decode_search_context,
    proposal_id,
    schedule_id,
)
from opop.gpu.search.mutation import RegisteredRewrite, RewriteKind
from opop.gpu.search.surrogate import AblationMode, AcquisitionKind, AcquisitionParameters


def _context(store: ArtifactStore) -> SearchContext:
    # Given real Task15 object IDs persisted through the artifact store.
    identifiers = tuple(store.add(ArtifactKind.MANIFEST, name.encode()) for name in (
        "policy", "semantic", "environment", "compiler", "backend", "input", "suite", "method",
    ))
    return SearchContext(*identifiers)


def _campaign(store: ArtifactStore) -> CampaignContext:
    return CampaignContext(
        _context(store),
        ALLOWED_SEEDS[0],
        OperationFamily.MATMUL,
        Architecture.H100,
        SearchSuite.TUNING,
        SearchBudget(proposals=2),
        AcquisitionParameters(AcquisitionKind.UCB, exploration=1.0, improvement=0.5, seed=17),
        (RegisteredRewrite(RewriteKind.TILE_M, 1),),
        (CandidateParameters("root", 8, 4, 2),),
    )


def _contexts(context: SearchContext) -> tuple[SearchContext, ...]:
    values = tuple(ArtifactId("sha256:" + character * 64) for character in "01234567")
    return (
        replace(context, policy_id=values[0]), replace(context, semantic_id=values[1]),
        replace(context, environment_id=values[2]), replace(context, compiler_id=values[3]),
        replace(context, backend_id=values[4]), replace(context, input_id=values[5]),
        replace(context, suite_id=values[6]), replace(context, method_id=values[7]),
    )


def test_context_codecs_round_trip_real_artifact_store_ids(tmp_path) -> None:
    # Given a context made from actual stored Task15 objects.
    context = _context(ArtifactStore(tmp_path / "objects"))

    # When each strict codec decodes its canonical bytes.
    decoded = decode_search_context(context.encode())

    # Then the typed, complete context is exactly recovered.
    assert decoded == context


def test_campaign_id_binds_every_context_budget_acquisition_rewrite_and_root_field(tmp_path) -> None:
    # Given one complete tuning campaign.
    campaign = _campaign(ArtifactStore(tmp_path / "objects"))
    baseline = campaign_id(campaign)

    # When any required context or campaign field changes.
    changed = (
        *(replace(campaign, context=context) for context in _contexts(campaign.context)),
        replace(campaign, seed=ALLOWED_SEEDS[1]),
        replace(campaign, operation_family=OperationFamily.ATTENTION),
        replace(campaign, architecture=Architecture.H200),
        *(replace(campaign, budget=budget) for budget in (SearchBudget(proposals=3), SearchBudget(compiles=97), SearchBudget(micro=49), SearchBudget(representative=25), SearchBudget(full_evaluations=9), SearchBudget(gpu_seconds=3601.0))),
        *(replace(campaign, acquisition=acquisition) for acquisition in (AcquisitionParameters(AcquisitionKind.EI, 1.0, 0.5, 17), AcquisitionParameters(AcquisitionKind.UCB, 2.0, 0.5, 17), AcquisitionParameters(AcquisitionKind.UCB, 1.0, 1.0, 17), AcquisitionParameters(AcquisitionKind.UCB, 1.0, 0.5, 29), AcquisitionParameters(AcquisitionKind.UCB, 1.0, 0.5, 17, AblationMode.NUMERICAL_ONLY))),
        *(replace(campaign, rewrites=(RegisteredRewrite(kind, delta),))
          for kind, delta in ((RewriteKind.TILE_N, 1), (RewriteKind.TILE_M, 2))),
        *(replace(campaign, roots=(CandidateParameters("other-label", *numbers),))
          for numbers in ((16, 4, 2), (8, 8, 2), (8, 4, 3))),
    )

    # Then the immutable campaign content address changes every time.
    assert all(campaign_id(item) != baseline for item in changed)


def test_cache_identity_binds_execution_but_not_proposal_lineage(tmp_path) -> None:
    # Given one canonical schedule and execution identity.
    campaign = _campaign(ArtifactStore(tmp_path / "objects"))
    candidate = CandidateParameters("label-a", 8, 4, 2)
    identity = SearchCacheIdentity(campaign.context, campaign.seed, campaign.operation_family, campaign.architecture, campaign.suite, schedule_id(candidate), candidate_id(candidate), Fidelity.MICRO)

    # When every execution field changes, but proposal lineage changes separately.
    changed = (
        *(replace(identity, context=context) for context in _contexts(identity.context)),
        replace(identity, seed=ALLOWED_SEEDS[1]),
        replace(identity, operation_family=OperationFamily.ATTENTION),
        replace(identity, architecture=Architecture.H200),
        replace(identity, schedule_id=schedule_id(CandidateParameters("other", 16, 4, 2))),
        replace(identity, candidate_id=candidate_id(CandidateParameters("other", 16, 4, 2))),
        replace(identity, fidelity=Fidelity.FULL_TUNING),
    )

    # Then each execution field changes its cache key, while lineage is proposal-only.
    assert all(item.cache_key != identity.cache_key for item in changed)
    assert proposal_id(campaign, 0, identity.schedule_id, "lineage-a") != proposal_id(campaign, 0, identity.schedule_id, "lineage-b")
    assert decode_search_cache_identity(identity.encode()) == identity


def test_numeric_candidate_and_schedule_ids_ignore_labels_and_lineage() -> None:
    # Given identical schedule numbers with unrelated labels and lineage.
    first = CandidateParameters("first", 8, 4, 2)
    second = CandidateParameters("second", 8, 4, 2)

    # When IDs are derived from numeric schedule content.
    # Then labels and lineage cannot change either canonical content ID.
    assert candidate_id(first) == candidate_id(second)
    assert schedule_id(first) == schedule_id(second)


@pytest.mark.parametrize("encoded", (b"", b"{}", b'{"schema":"unknown","version":1}'))
def test_codecs_reject_blank_or_unknown_schema(encoded: bytes) -> None:
    # Given malformed or unknown identity documents.
    # When a strict context codec parses the boundary bytes.
    # Then it rejects rather than constructing an untyped partial context.
    with pytest.raises(GpuSearchError):
        decode_search_context(encoded)


def test_contexts_reject_malformed_hashes_held_out_suites_and_duplicates(tmp_path) -> None:
    # Given a valid stored context and campaign inputs.
    store = ArtifactStore(tmp_path / "objects")
    context = _context(store)

    # When hashes, suites, or ordered identifiers violate the contract.
    # Then construction fails closed.
    with pytest.raises(GpuSearchError):
        replace(context, policy_id=ArtifactId("sha256:not-a-hash"))
    with pytest.raises(GpuSearchError):
        replace(_campaign(store), suite=SearchSuite.HELD_OUT)
    with pytest.raises(GpuSearchError):
        CampaignContext(context, 17, OperationFamily.MATMUL, Architecture.H100, SearchSuite.TUNING, SearchBudget(), AcquisitionParameters(AcquisitionKind.RANDOM), (), (CandidateParameters("a", 8, 4, 2), CandidateParameters("b", 8, 4, 2)))


def test_campaign_codec_round_trips_complete_canonical_context(tmp_path) -> None:
    # Given a complete campaign context.
    campaign = _campaign(ArtifactStore(tmp_path / "objects"))

    # When its strict codec is decoded.
    # Then every canonical campaign field remains bound.
    assert decode_campaign_context(campaign.encode()) == campaign
