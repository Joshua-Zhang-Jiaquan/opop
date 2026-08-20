from __future__ import annotations

import json
from dataclasses import replace

import pytest

from opop.gpu.artifacts import ArtifactKind, ArtifactStore, JournalIntegrityError, canonical_json_bytes, sha256_id
from opop.gpu.search.analytical import DEFAULT_AVAILABLE_VRAM_BYTES, DeterministicAnalyticalAdapter
from opop.gpu.search.domain import Architecture, CandidateParameters, OperationFamily, SearchBudget, SearchSuite
from opop.gpu.search.evaluator import DeterministicSyntheticEvaluator
from opop.gpu.search.identity import CampaignContext, SearchContext, canonical_schedule_id
from opop.gpu.search.journal import CampaignJournal, ProposalSelected
from opop.gpu.search.loop import SearchArtifacts, SearchConfig, run_search
from opop.gpu.search.mutation import RegisteredRewrite, RewriteKind
from opop.gpu.search.replay import CampaignReplayRequest, replay_search
from opop.gpu.search.surrogate import AcquisitionKind, AcquisitionParameters


def _campaign(store: ArtifactStore, vram: int = DEFAULT_AVAILABLE_VRAM_BYTES) -> CampaignContext:
    identifiers = tuple(store.add(ArtifactKind.MANIFEST, f"context.{index}".encode()) for index in range(8))
    return CampaignContext(
        SearchContext(*identifiers),
        17,
        OperationFamily.MATMUL,
        Architecture.H100,
        SearchSuite.TUNING,
        SearchBudget(proposals=3, compiles=3, micro=3, representative=3, full_evaluations=3, gpu_seconds=30.0),
        AcquisitionParameters(AcquisitionKind.UCB, seed=17),
        (RegisteredRewrite(RewriteKind.TILE_M, 1),),
        (CandidateParameters("root", 2, 2, 1),),
        available_vram_bytes=vram,
    )


def test_strict_replay_rejects_acquisition_state_drift_after_evaluator_is_discarded(tmp_path) -> None:
    # Given a completed campaign and no evaluator available to replay it.
    store = ArtifactStore(tmp_path / "objects")
    campaign = _campaign(store)
    journal_path = tmp_path / "campaign.jsonl"
    run_search(
        SearchConfig(
            campaign,
            DeterministicSyntheticEvaluator(score=lambda candidate: float(candidate.tile_m)),
            DeterministicAnalyticalAdapter(),
            store,
            SearchArtifacts(tmp_path / "cache", journal_path),
        )
    )
    lines = journal_path.read_bytes().splitlines()

    # When a recorded acquisition state is changed but its JSON remains canonical.
    selected = json.loads(lines[1])
    selected["acquisition_decision"]["draw_index"] = 9
    lines[1] = canonical_json_bytes(selected)
    finalization = json.loads(lines[-1])
    finalization["journal_id"] = sha256_id(b"".join(lines[:-1]))
    lines[-1] = canonical_json_bytes(finalization)
    journal_path.write_bytes(b"\n".join(lines) + b"\n")

    # Then strict replay recomputes and rejects the drift without evaluator fallback.
    with pytest.raises(JournalIntegrityError, match="acquisition drift"):
        replay_search(CampaignReplayRequest(CampaignJournal(journal_path), campaign, store, tmp_path / "cache"))


def test_strict_replay_binds_stage_source_provenance_into_final_state(tmp_path) -> None:
    # Given a completed cold campaign and its cache directory.
    store = ArtifactStore(tmp_path / "objects")
    campaign = _campaign(store)
    journal_path = tmp_path / "campaign.jsonl"
    run_search(SearchConfig(campaign, DeterministicSyntheticEvaluator(score=lambda candidate: float(candidate.tile_m)), DeterministicAnalyticalAdapter(), store, SearchArtifacts(tmp_path / "cache", journal_path)))
    lines = journal_path.read_bytes().splitlines()

    # When a stage is relabeled as a cache hit and only the prefix binding is recomputed.
    stage = next(index for index, line in enumerate(lines) if json.loads(line)["kind"] == "StageCompleted")
    value = json.loads(lines[stage])
    value["source"] = "CACHE_HIT"
    lines[stage] = canonical_json_bytes(value)
    finalization = json.loads(lines[-1])
    finalization["journal_id"] = sha256_id(b"".join(lines[:-1]))
    lines[-1] = canonical_json_bytes(finalization)
    journal_path.write_bytes(b"\n".join(lines) + b"\n")

    # Then state provenance cannot be forged by rebinding only the journal prefix.
    with pytest.raises(JournalIntegrityError, match="finalization evidence"):
        replay_search(CampaignReplayRequest(CampaignJournal(journal_path), campaign, store, tmp_path / "cache"))


def test_strict_replay_rejects_acquisition_decision_outside_the_frontier(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Given a completed campaign whose recorded decision is returned with an unavailable candidate.
    store = ArtifactStore(tmp_path / "objects")
    campaign = _campaign(store)
    journal_path = tmp_path / "campaign.jsonl"
    run_search(SearchConfig(campaign, DeterministicSyntheticEvaluator(score=lambda candidate: float(candidate.tile_m)), DeterministicAnalyticalAdapter(), store, SearchArtifacts(tmp_path / "cache", journal_path)))
    journal = CampaignJournal(journal_path)
    events = journal.records()
    selected = events[1]
    assert isinstance(selected, ProposalSelected)
    outside = CandidateParameters("outside", 9, 9, 1)
    decision = replace(selected.decision, candidate=outside, schedule_id=str(canonical_schedule_id(outside)))
    forged = ProposalSelected(selected.sequence, selected.proposal_id, outside, canonical_schedule_id(outside), selected.lineage, decision)

    def unavailable_decision(*_: object) -> object:
        return decision

    monkeypatch.setattr("opop.gpu.search.replay.AcquisitionStrategy.decide", unavailable_decision)
    monkeypatch.setattr(CampaignJournal, "records", lambda _: (*events[:1], forged, *events[2:]))

    # When replay resolves the selected candidate against the live frontier.
    # Then it raises the typed integrity rejection before Frontier.take can receive None.
    with pytest.raises(JournalIntegrityError, match="outside its frontier"):
        replay_search(CampaignReplayRequest(journal, campaign, store, tmp_path / "cache"))


def test_strict_replay_rejects_analytical_cap_drift(tmp_path) -> None:
    # Given a completed campaign recorded under the default 80GB analytical ceiling.
    store = ArtifactStore(tmp_path / "objects")
    campaign = _campaign(store)
    journal_path = tmp_path / "campaign.jsonl"
    run_search(SearchConfig(campaign, DeterministicSyntheticEvaluator(score=lambda candidate: float(candidate.tile_m)), DeterministicAnalyticalAdapter(), store, SearchArtifacts(tmp_path / "cache", journal_path)))

    # When replay substitutes a feasibility gate with a different VRAM ceiling.
    # Then strict replay fails closed on the recorded-cap binding before acquisition.
    with pytest.raises(JournalIntegrityError, match="cap drift"):
        replay_search(CampaignReplayRequest(CampaignJournal(journal_path), campaign, store, tmp_path / "cache", DeterministicAnalyticalAdapter(16 * 1024 * 1024 * 1024)))


def test_strict_replay_recovers_the_recorded_analytical_cap(tmp_path) -> None:
    # Given a completed campaign recorded under an explicit 16GB analytical ceiling.
    store = ArtifactStore(tmp_path / "objects")
    constrained = 16 * 1024 * 1024 * 1024
    campaign = _campaign(store, vram=constrained)
    journal_path = tmp_path / "campaign.jsonl"
    run_search(SearchConfig(campaign, DeterministicSyntheticEvaluator(score=lambda candidate: float(candidate.tile_m)), DeterministicAnalyticalAdapter(constrained), store, SearchArtifacts(tmp_path / "cache", journal_path)))
    journal = CampaignJournal(journal_path)

    # When replay supplies no adapter of its own.
    replayed = replay_search(CampaignReplayRequest(journal, campaign, store, tmp_path / "cache"))

    # Then the recorded ceiling is synthesized faithfully and the digest matches.
    assert replayed.digest() == str(journal.finalization().state_id)
    with pytest.raises(JournalIntegrityError, match="cap drift"):
        replay_search(CampaignReplayRequest(journal, campaign, store, tmp_path / "cache", DeterministicAnalyticalAdapter()))


@pytest.mark.parametrize(
    "field",
    ("counters", "stop_evidence", "incumbent_proposal_id", "stagnation", "journal_id"),
)
def test_strict_replay_rejects_each_finalization_binding_drift(tmp_path, field: str) -> None:
    # Given a completed campaign with a sealed finalization record.
    store = ArtifactStore(tmp_path / "objects")
    campaign = _campaign(store)
    journal_path = tmp_path / "campaign.jsonl"
    run_search(
        SearchConfig(
            campaign,
            DeterministicSyntheticEvaluator(score=lambda candidate: float(candidate.tile_m)),
            DeterministicAnalyticalAdapter(),
            store,
            SearchArtifacts(tmp_path / "cache", journal_path),
        )
    )
    lines = journal_path.read_bytes().splitlines()
    finalization = json.loads(lines[-1])

    # When one final counter, stop, incumbent, or journal-prefix binding drifts.
    match field:
        case "counters":
            finalization[field][0] += 1
        case "stop_evidence":
            finalization[field] = "stagnation"
        case "incumbent_proposal_id":
            finalization[field] = "sha256:" + "0" * 64
        case "stagnation":
            finalization[field] += 1
        case "journal_id":
            finalization[field] = "sha256:" + "0" * 64
        case unreachable:
            raise AssertionError(unreachable)
    lines[-1] = canonical_json_bytes(finalization)
    journal_path.write_bytes(b"\n".join(lines) + b"\n")

    # Then strict replay refuses every finalized-state or prefix mismatch.
    with pytest.raises(JournalIntegrityError):
        replay_search(CampaignReplayRequest(CampaignJournal(journal_path), campaign, store, tmp_path / "cache"))
