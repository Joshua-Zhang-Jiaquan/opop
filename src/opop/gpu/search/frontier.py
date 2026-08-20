from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Final

from opop.gpu.artifacts import ArtifactId

from .domain import CandidateParameters, GpuSearchError, ProposalId
from .identity import CampaignContext, canonical_candidate_id, canonical_schedule_id, proposal_id
from .mutation import RegisteredRewrite, expand_registered

_PROPOSAL_CAP: Final[int] = 192


@dataclass(frozen=True, slots=True)
class FrontierProposal:
    id: ProposalId
    candidate: CandidateParameters
    schedule_id: ArtifactId
    parent_proposal_id: ProposalId | None
    generation: int
    rewrite: RegisteredRewrite | None


class MutationFrontier:
    """Lazily expands selected canonical proposals in configured rewrite order."""

    def __init__(self, campaign: CampaignContext, roots: tuple[CandidateParameters, ...] | None = None) -> None:
        self._campaign = campaign
        self._pending: deque[FrontierProposal] = deque()
        self._emitted: list[FrontierProposal] = []
        self._selected: set[ProposalId] = set()
        self._content_by_candidate_id: dict[str, ArtifactId] = {}
        self._content_ids: set[ArtifactId] = set()
        for root in campaign.roots if roots is None else roots:
            self._enqueue(root, None, 0, None)

    def available(self) -> tuple[FrontierProposal, ...]:
        """Return every current selectable proposal without consuming the frontier."""
        if len(self._emitted) >= _PROPOSAL_CAP:
            return ()
        return tuple(self._pending)

    def take(self, proposal: FrontierProposal) -> FrontierProposal:
        """Consume one proposal that was present in the current pending frontier."""
        if len(self._emitted) >= _PROPOSAL_CAP or proposal not in self._pending:
            raise GpuSearchError("proposal is not available from this frontier")
        self._pending.remove(proposal)
        self._emitted.append(proposal)
        return proposal

    def select(self, proposal: FrontierProposal) -> None:
        if proposal.id not in {item.id for item in self._emitted}:
            raise GpuSearchError("selected proposal was not emitted by this frontier")
        if proposal.id in self._selected:
            raise GpuSearchError("proposal may be selected only once")
        self._selected.add(proposal.id)
        children = expand_registered(proposal.candidate, self._campaign.rewrites)
        for child, rewrite in zip(children, self._campaign.rewrites, strict=True):
            self._enqueue(child.candidate, proposal.id, proposal.generation + 1, rewrite)

    def _enqueue(
        self,
        candidate: CandidateParameters,
        parent_proposal_id: ProposalId | None,
        generation: int,
        rewrite: RegisteredRewrite | None,
    ) -> None:
        content_id = canonical_candidate_id(candidate)
        existing = self._content_by_candidate_id.get(candidate.id)
        if existing is not None and existing != content_id:
            raise GpuSearchError("candidate ID/content collision")
        self._content_by_candidate_id[candidate.id] = content_id
        if content_id in self._content_ids:
            return
        self._content_ids.add(content_id)
        canonical = CandidateParameters(str(content_id), candidate.tile_m, candidate.tile_n, candidate.stages)
        schedule = canonical_schedule_id(canonical)
        if parent_proposal_id is None:
            lineage = "root"
        else:
            if rewrite is None:
                raise GpuSearchError("child proposal requires its generating rewrite")
            lineage = f"{parent_proposal_id}:{rewrite.kind.value}:{rewrite.delta:+d}"
        identifier = proposal_id(self._campaign, len(self._emitted) + len(self._pending), schedule, lineage)
        self._pending.append(FrontierProposal(identifier, canonical, schedule, parent_proposal_id, generation, rewrite))


__all__ = ("FrontierProposal", "MutationFrontier")
