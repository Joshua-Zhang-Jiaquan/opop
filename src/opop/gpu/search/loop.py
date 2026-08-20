from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from opop.gpu.artifacts import ArtifactId, ArtifactKind, ArtifactStore, canonical_json_bytes

from .analytical import AnalyticalAdapter
from .budget import BudgetState, StageCostEstimate, StopEvidence, admit_proposal, reconcile, reserve
from .domain import Counters, EvaluationFailure, GpuSearchError, Incumbent, JournalRow, Lineage, LineageId, ProposalId, SearchSuite, StopReason
from .evaluator import SearchEvaluator, StageEvaluation
from .frontier import FrontierProposal, MutationFrontier
from .identity import CampaignContext, SearchCacheIdentity, candidate_id
from .journal import CampaignFinalized, CampaignJournal, CampaignStarted, ProposalSelected, StageCompleted, StopEvidence as JournalStopEvidence
from .promotion import LADDER, PromotionState
from .stage_cache import SearchEvaluatorCache, StageEvaluationRecord, stage_evaluation_bytes
from .state import campaign_state_id
from .surrogate import AcquisitionState, ObservationRecord, AcquisitionStrategy


@dataclass(frozen=True, slots=True)
class SearchArtifacts:
    cache_root: Path
    journal_path: Path


@dataclass(frozen=True, slots=True)
class SearchConfig:
    campaign: CampaignContext
    evaluator: SearchEvaluator
    analytical: AnalyticalAdapter
    store: ArtifactStore
    artifacts: SearchArtifacts

    def __post_init__(self) -> None:
        if self.campaign.suite is not SearchSuite.TUNING:
            raise GpuSearchError("held-out suite is inaccessible to search")
        if getattr(self.analytical, "available_vram_bytes", None) != self.campaign.available_vram_bytes:
            raise GpuSearchError("search analytical adapter must match the campaign available VRAM")


@dataclass(frozen=True, slots=True)
class SearchResult:
    campaign: CampaignContext
    journal: tuple[JournalRow, ...]
    counters: Counters
    stop_reason: StopReason
    incumbent: Incumbent | None
    journal_path: Path


def _identity(campaign: CampaignContext, proposal: FrontierProposal, stage_index: int) -> SearchCacheIdentity:
    return SearchCacheIdentity(campaign.context, campaign.seed, campaign.operation_family, campaign.architecture, campaign.suite, proposal.schedule_id, candidate_id(proposal.candidate), LADDER[stage_index])


def _lineage(proposal: FrontierProposal) -> Lineage:
    rewrite = "registered_seed" if proposal.rewrite is None else f"{proposal.rewrite.kind.value}:{proposal.rewrite.delta:+d}:{proposal.rewrite.mode.value}"
    return Lineage(LineageId(str(proposal.id)), proposal.parent_proposal_id, proposal.generation, rewrite)


def _reservation_id(store: ArtifactStore, identity: SearchCacheIdentity, estimate: StageCostEstimate) -> ArtifactId:
    return store.add(ArtifactKind.MANIFEST, canonical_json_bytes({"identity": identity.encode().decode("utf-8"), "maximum": estimate.maximum_gpu_seconds}))


def _record(evaluation: StageEvaluation) -> StageEvaluationRecord:
    return StageEvaluationRecord(evaluation.identity, evaluation.outcome, evaluation.score, evaluation.artifacts, evaluation.failure_artifact_id)


def _stage(config: SearchConfig, cache: SearchEvaluatorCache, state: BudgetState, proposal: FrontierProposal, stage_index: int) -> tuple[BudgetState, StageEvaluationRecord, str, ArtifactId] | StopEvidence:
    identity = _identity(config.campaign, proposal, stage_index)
    cached = cache.get(identity)
    if cached is not None:
        estimate = StageCostEstimate(cached.outcome.gpu_seconds, cached.outcome.gpu_seconds)
        reserved = reserve(state, config.campaign.budget, identity, estimate)
        if isinstance(reserved, StopEvidence):
            return reserved
        next_state, reservation = reserved
        return reconcile(next_state, reservation, cached.outcome.gpu_seconds), cached, "CACHE_HIT", _reservation_id(config.store, identity, estimate)
    estimate = config.evaluator.estimate(identity, proposal.candidate)
    reserved = reserve(state, config.campaign.budget, identity, estimate)
    if isinstance(reserved, StopEvidence):
        return reserved
    next_state, reservation = reserved
    evaluated = config.evaluator.evaluate(identity, proposal.candidate, reservation)
    record = _record(evaluated)
    if record.identity != identity or record.outcome.gpu_seconds > estimate.maximum_gpu_seconds:
        raise GpuSearchError("evaluator violated its reserved stage contract")
    cache.put(identity, record)
    return reconcile(next_state, reservation, record.outcome.gpu_seconds), record, "COLD", _reservation_id(config.store, identity, estimate)


def _finalize(journal: CampaignJournal, rows: list[JournalRow], provenance: list[tuple[str, ArtifactId]], state: BudgetState, stop: StopReason, incumbent: Incumbent | None, stagnation: int) -> None:
    state_id = campaign_state_id(tuple(rows), tuple(provenance), state.counters, stop, incumbent, stagnation)
    journal.finalize(CampaignFinalized(len(journal.records()), tuple(row.proposal_id for row in rows), state.counters, JournalStopEvidence(stop), stagnation, None if incumbent is None else ProposalId(str(incumbent.lineage.id)), state_id, journal.prefix_id()))


def run_search(config: SearchConfig) -> SearchResult:
    journal = CampaignJournal(config.artifacts.journal_path)
    if journal.records():
        raise GpuSearchError("campaign journal must be fresh")
    cache, frontier, state = SearchEvaluatorCache(config.artifacts.cache_root, config.store), MutationFrontier(config.campaign), BudgetState()
    journal.append(CampaignStarted(0, config.campaign))
    rows: list[JournalRow] = []
    provenance: list[tuple[str, ArtifactId]] = []
    acquisition, incumbent, stagnation, stop = AcquisitionState(), None, 0, StopReason.EXHAUSTED
    while pool := frontier.available():
        if state.counters.proposals >= config.campaign.budget.proposals:
            stop = StopReason.PROPOSAL_CAP
            break
        if state.counters.compiles >= config.campaign.budget.compiles:
            stop = StopReason.COMPILE_CAP
            break
        if state.counters.micro >= config.campaign.budget.micro:
            stop = StopReason.MICRO_CAP
            break
        if state.counters.representative >= config.campaign.budget.representative:
            stop = StopReason.REPRESENTATIVE_CAP
            break
        if state.counters.full_evaluations >= config.campaign.budget.full_evaluations:
            stop = StopReason.FULL_CAP
            break
        if acquisition.oom_limit is not None and not any(acquisition.oom_feasible(item.candidate) for item in pool):
            stop = StopReason.EXHAUSTED
            break
        decision = AcquisitionStrategy(config.campaign.acquisition).decide(tuple(item.candidate for item in pool), acquisition, config.analytical)
        admitted = admit_proposal(state, config.campaign.budget)
        if isinstance(admitted, StopEvidence):
            stop = admitted.reason
            break
        proposal = frontier.take(next(item for item in pool if item.candidate == decision.candidate))
        frontier.select(proposal)
        lineage = _lineage(proposal)
        journal.append(ProposalSelected(len(journal.records()), proposal.id, proposal.candidate, proposal.schedule_id, lineage, decision))
        state, promotion, records = admitted, PromotionState(), []
        for stage_index in range(len(LADDER)):
            completed = _stage(config, cache, state, proposal, stage_index)
            if isinstance(completed, StopEvidence):
                stop = completed.reason
                break
            state, record, source, reservation_id = completed
            promotion = promotion.accept(record.outcome)
            stage_bytes = stage_evaluation_bytes(record)
            manifest_id = config.store.add(ArtifactKind.MANIFEST, stage_bytes)
            journal.append(StageCompleted(len(journal.records()), proposal.id, stage_index, source, reservation_id, manifest_id, stage_bytes))
            provenance.append((source, manifest_id))
            records.append(record)
            if record.outcome.failure is not None:
                break
        if not records:
            break
        final = records[-1]
        score = final.score if final.outcome.failure is None and final.identity.fidelity is LADDER[-1] else None
        failure = final.outcome.failure
        if score is not None and not math.isfinite(score):
            failure, score = EvaluationFailure.NONFINITE, None
        rows.append(JournalRow(proposal.id, proposal.candidate, lineage, promotion.completed, failure, score))
        if score is not None:
            acquisition = acquisition.observe(ObservationRecord(proposal.candidate, score)).advance()
            if incumbent is None or score > incumbent.score:
                incumbent, stagnation = Incumbent(proposal.candidate, score, lineage), 0
            else:
                stagnation += 1
        else:
            if failure is EvaluationFailure.OOM:
                acquisition = acquisition.observe_oom(proposal.candidate.required_vram_bytes).advance()
            else:
                acquisition = acquisition.advance()
            if promotion.completed and promotion.completed[-1] is LADDER[-1]:
                stagnation += 1
        # The analytical adapter declares every candidate above its available VRAM
        # infeasible, so an incumbent that fills the device uses the maximum
        # feasible memory. VRAM saturation alone does NOT certify score
        # optimality (a same-VRAM candidate can score higher), and the analytical
        # gate can be bypassed in NUMERICAL_ONLY mode, so the loop only stops with
        # VRAM_CAP when the evaluator certifies a global score upper bound AND
        # the incumbent reaches exactly the device capacity.
        bound = config.evaluator.score_upper_bound
        if (
            incumbent is not None
            and bound is not None
            and incumbent.score >= bound
            and incumbent.candidate.required_vram_bytes == config.analytical.available_vram_bytes
        ):
            stop = StopReason.VRAM_CAP
            break
        if stop is not StopReason.EXHAUSTED or stagnation >= config.campaign.budget.nonimprovement_limit:
            stop = StopReason.STAGNATION if stop is StopReason.EXHAUSTED else stop
            break
    if stop is StopReason.EXHAUSTED and state.counters.proposals >= config.campaign.budget.proposals:
        stop = StopReason.PROPOSAL_CAP
    _finalize(journal, rows, provenance, state, stop, incumbent, stagnation)
    return SearchResult(config.campaign, tuple(rows), state.counters, stop, incumbent, journal.path)
