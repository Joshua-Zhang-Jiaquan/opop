from __future__ import annotations

import pytest

from opop.gpu.artifacts import sha256_id
from opop.gpu.search.domain import Architecture, CandidateParameters, GpuSearchError, OperationFamily, SearchBudget, SearchSuite
from opop.gpu.search.frontier import MutationFrontier
from opop.gpu.search.identity import CampaignContext, SearchContext
from opop.gpu.search.mutation import RegisteredRewrite, RewriteKind
from opop.gpu.search.surrogate import AcquisitionKind, AcquisitionParameters


def _campaign(
    roots: tuple[CandidateParameters, ...], rewrites: tuple[RegisteredRewrite, ...]
) -> CampaignContext:
    context = SearchContext(*(sha256_id(f"context.{index}".encode()) for index in range(8)))
    return CampaignContext(
        context,
        17,
        OperationFamily.MATMUL,
        Architecture.SM89,
        SearchSuite.TUNING,
        SearchBudget(),
        AcquisitionParameters(AcquisitionKind.RANDOM),
        rewrites,
        roots,
    )


def test_frontier_expands_selected_proposals_in_generation_order() -> None:
    # Given a root and every registered rewrite.
    frontier = MutationFrontier(
        _campaign((CandidateParameters("root", 2, 2, 1),), tuple(RegisteredRewrite(kind, 1) for kind in RewriteKind))
    )

    # When the root is selected, then each configured rewrite is lazily appended.
    root = frontier.take(frontier.available()[0])
    frontier.select(root)
    children = tuple(frontier.take(frontier.available()[0]) for _ in RewriteKind)

    # Then parents precede children and canonical schedule IDs identify all proposals.
    assert root.generation == 0
    assert root.parent_proposal_id is None
    assert tuple(child.generation for child in children if child is not None) == (1, 1, 1)
    assert all(child is not None and child.parent_proposal_id == root.id for child in children)
    assert len({child.schedule_id for child in children if child is not None}) == len(RewriteKind)


def test_frontier_exposes_the_full_pending_pool_and_takes_only_the_selected_proposal() -> None:
    # Given two distinct roots in insertion order.
    frontier = MutationFrontier(
        _campaign(
            (CandidateParameters("first", 2, 2, 1), CandidateParameters("chosen", 8, 8, 1)),
            (),
        )
    )

    # When the second proposal is taken from the current pending pool.
    pool = frontier.available()
    selected = frontier.take(pool[1])

    # Then FIFO was not consumed and only the selected proposal became emitted.
    assert selected == pool[1]
    assert frontier.available() == (pool[0],)


def test_frontier_skips_content_duplicates_and_reaches_cap_across_generations() -> None:
    # Given overlapping roots and a single monotonically expanding rewrite.
    campaign = _campaign(
        (CandidateParameters("one", 1, 1, 1), CandidateParameters("two", 2, 1, 1)),
        (RegisteredRewrite(RewriteKind.TILE_M, 1),),
    )
    frontier = MutationFrontier(campaign)

    # When every proposal is selected, then duplicate content is skipped and expansion remains lazy.
    selected = []
    while available := frontier.available():
        proposal = frontier.take(available[0])
        selected.append(proposal)
        frontier.select(proposal)

    # Then the configured proposal cap is reached by recursive generations deterministically.
    assert len(selected) == 192
    assert selected[1].generation == 0
    assert selected[2].generation == 1
    assert all(proposal.parent_proposal_id is None or proposal.parent_proposal_id in {item.id for item in selected[:index]} for index, proposal in enumerate(selected))


def test_frontier_rejects_candidate_identifier_content_collision() -> None:
    # Given two roots that claim one candidate identifier for distinct schedules.
    campaign = _campaign(
        (CandidateParameters("shared", 1, 1, 1), CandidateParameters("shared", 2, 1, 1)),
        (),
    )

    # When the frontier registers the roots, then content identity cannot be overwritten.
    with pytest.raises(GpuSearchError, match="collision"):
        MutationFrontier(campaign, (CandidateParameters("shared", 1, 1, 1), CandidateParameters("shared", 2, 1, 1)))
