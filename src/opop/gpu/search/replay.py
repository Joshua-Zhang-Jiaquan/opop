from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from opop.gpu.artifacts import ArtifactId, ArtifactKind, ArtifactStore, JournalIntegrityError

from .analytical import AnalyticalAdapter, DeterministicAnalyticalAdapter
from .budget import BudgetState, StageCostEstimate, StopEvidence, admit_proposal, reconcile, reserve
from .domain import Counters, EvaluationFailure, Incumbent, JournalRow, Lineage, LineageId, ProposalId, StopReason
from .frontier import FrontierProposal, MutationFrontier
from .identity import CampaignContext, SearchCacheIdentity, candidate_id
from .journal import CampaignFinalized, CampaignJournal, CampaignStarted, ProposalSelected, StageCompleted
from .promotion import LADDER, PromotionState
from .stage_cache import SearchEvaluatorCache, StageEvaluationRecord, decode_stage_evaluation
from .state import campaign_state_id
from .surrogate import AcquisitionState, AcquisitionStrategy, ObservationRecord


@dataclass(frozen=True, slots=True)
class CampaignReplayRequest:
    journal: CampaignJournal
    campaign: CampaignContext
    store: ArtifactStore
    cache_root: Path
    analytical: AnalyticalAdapter | None = None


@dataclass(frozen=True, slots=True)
class ReplayState:
    journal: tuple[JournalRow, ...]
    counters: Counters
    stop_reason: StopReason
    incumbent: Incumbent | None
    stagnation: int
    provenance: tuple[tuple[str, ArtifactId], ...]

    def digest(self) -> str:
        return str(campaign_state_id(self.journal, self.provenance, self.counters, self.stop_reason, self.incumbent, self.stagnation))


def _identity(campaign: CampaignContext, proposal: FrontierProposal, stage_index: int) -> SearchCacheIdentity:
    return SearchCacheIdentity(campaign.context, campaign.seed, campaign.operation_family, campaign.architecture, campaign.suite, proposal.schedule_id, candidate_id(proposal.candidate), LADDER[stage_index])


def _lineage(proposal: FrontierProposal) -> Lineage:
    rewrite = "registered_seed" if proposal.rewrite is None else f"{proposal.rewrite.kind.value}:{proposal.rewrite.delta:+d}:{proposal.rewrite.mode.value}"
    return Lineage(LineageId(str(proposal.id)), proposal.parent_proposal_id, proposal.generation, rewrite)


def _reservation(request: CampaignReplayRequest, event: StageCompleted, identity: SearchCacheIdentity) -> StageCostEstimate:
    record = request.store.get(event.reservation)
    if record.kind is not ArtifactKind.MANIFEST:
        raise JournalIntegrityError("campaign reservation is not a manifest")
    try:
        value = json.loads(record.payload)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise JournalIntegrityError("campaign reservation is malformed") from error
    if not isinstance(value, dict) or set(value) != {"identity", "maximum"} or value["identity"] != identity.encode().decode("utf-8") or not isinstance(value["maximum"], (int, float)):
        raise JournalIntegrityError("campaign reservation drifted")
    return StageCostEstimate(float(value["maximum"]), float(value["maximum"]))


def replay_search(request: CampaignReplayRequest) -> ReplayState:
    events = request.journal.records()
    if not events or not isinstance(events[0], CampaignStarted) or events[0].context != request.campaign:
        raise JournalIntegrityError("campaign context drift")
    analytical = request.analytical
    if analytical is None:
        analytical = DeterministicAnalyticalAdapter(request.campaign.available_vram_bytes)
    elif getattr(analytical, "available_vram_bytes", None) != request.campaign.available_vram_bytes:
        raise JournalIntegrityError("campaign analytical cap drift")
    final = request.journal.finalization()
    frontier, state, acquisition = MutationFrontier(request.campaign), BudgetState(), AcquisitionState()
    rows: list[JournalRow] = []
    provenance: list[tuple[str, ArtifactId]] = []
    incumbent: Incumbent | None = None
    stagnation = 0
    index = 1
    while index < len(events) - 1:
        selected = events[index]
        if not isinstance(selected, ProposalSelected):
            raise JournalIntegrityError("campaign proposal transition is missing")
        pool = frontier.available()
        if not pool:
            raise JournalIntegrityError("campaign proposal frontier drift")
        decision = AcquisitionStrategy(request.campaign.acquisition).decide(tuple(item.candidate for item in pool), acquisition, analytical)
        if decision != selected.decision:
            raise JournalIntegrityError("campaign acquisition drift")
        proposal = next((item for item in pool if item.candidate == decision.candidate), None)
        if proposal is None:
            raise JournalIntegrityError("campaign acquisition selected a proposal outside its frontier")
        proposal = frontier.take(proposal)
        if (proposal.id, proposal.candidate, proposal.schedule_id, _lineage(proposal)) != (selected.proposal_id, selected.candidate, selected.schedule_id, selected.lineage):
            raise JournalIntegrityError("campaign proposal frontier drift")
        admitted = admit_proposal(state, request.campaign.budget)
        if isinstance(admitted, StopEvidence):
            raise JournalIntegrityError("campaign proposal exceeds its budget")
        frontier.select(proposal)
        state, promotion, stages = admitted, PromotionState(), list[StageEvaluationRecord]()
        index += 1
        while index < len(events) - 1:
            event = events[index]
            if not isinstance(event, StageCompleted):
                break
            stage = event
            if stage.proposal_id != proposal.id or stage.stage_index != len(stages):
                raise JournalIntegrityError("campaign stage transition drift")
            identity = _identity(request.campaign, proposal, stage.stage_index)
            manifest = request.store.get(stage.stage_manifest_id)
            if manifest.kind is not ArtifactKind.MANIFEST or manifest.payload != stage.canonical_stage_bytes:
                raise JournalIntegrityError("campaign stage manifest is missing or drifted")
            record = decode_stage_evaluation(stage.canonical_stage_bytes, identity, request.store)
            cached = SearchEvaluatorCache(request.cache_root, request.store).get(identity)
            if (stage.source == "CACHE_HIT" and cached != record) or (stage.source == "COLD" and cached is None):
                raise JournalIntegrityError("campaign stage source drift")
            estimate = _reservation(request, stage, identity)
            reserved = reserve(state, request.campaign.budget, identity, estimate)
            if isinstance(reserved, StopEvidence) or record.outcome.gpu_seconds > estimate.maximum_gpu_seconds:
                raise JournalIntegrityError("campaign stage budget drift")
            state = reconcile(reserved[0], reserved[1], record.outcome.gpu_seconds)
            promotion = promotion.accept(record.outcome)
            stages.append(record)
            provenance.append((stage.source, stage.stage_manifest_id))
            index += 1
            if record.outcome.failure is not None:
                break
        if not stages:
            raise JournalIntegrityError("campaign proposal lacks stage evidence")
        last = stages[-1]
        score = last.score if last.outcome.failure is None and last.identity.fidelity is LADDER[-1] else None
        row = JournalRow(proposal.id, proposal.candidate, selected.lineage, promotion.completed, last.outcome.failure, score)
        rows.append(row)
        if score is not None:
            acquisition = acquisition.observe(ObservationRecord(proposal.candidate, score)).advance()
            if incumbent is None or score > incumbent.score:
                incumbent, stagnation = Incumbent(proposal.candidate, score, selected.lineage), 0
            else:
                stagnation += 1
        else:
            if last.outcome.failure is EvaluationFailure.OOM:
                acquisition = acquisition.observe_oom(proposal.candidate.required_vram_bytes).advance()
            else:
                acquisition = acquisition.advance()
            if promotion.completed and promotion.completed[-1] is LADDER[-1]:
                stagnation += 1
    _final(request, final, tuple(rows), tuple(provenance), state, incumbent, stagnation)
    return ReplayState(tuple(rows), state.counters, final.stop_evidence.reason, incumbent, stagnation, tuple(provenance))


def _final(request: CampaignReplayRequest, final: CampaignFinalized, rows: tuple[JournalRow, ...], provenance: tuple[tuple[str, ArtifactId], ...], state: BudgetState, incumbent: Incumbent | None, stagnation: int) -> None:
    incumbent_id = None if incumbent is None else ProposalId(str(incumbent.lineage.id))
    if final.proposal_ids != tuple(row.proposal_id for row in rows) or final.counters != state.counters or final.incumbent_proposal_id != incumbent_id:
        raise JournalIntegrityError("campaign finalization state drift")
    if final.stagnation != stagnation or final.state_id != campaign_state_id(rows, provenance, state.counters, final.stop_evidence.reason, incumbent, stagnation):
        raise JournalIntegrityError("campaign finalization evidence drift")
