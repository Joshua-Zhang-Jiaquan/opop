from __future__ import annotations

import json
import os
from types import SimpleNamespace

import pytest

from opop.gpu.artifacts import ArtifactId, ArtifactKind, ArtifactStore, JournalIntegrityError, sha256_id
from opop.gpu.search.domain import (
    ALLOWED_SEEDS,
    Architecture,
    CandidateParameters,
    Counters,
    Lineage,
    LineageId,
    OperationFamily,
    ProposalId,
    SearchBudget,
    SearchSuite,
    StopReason,
)
from opop.gpu.search.identity import CampaignContext, SearchContext, schedule_id
from opop.gpu.search.journal import (
    CampaignFinalized,
    CampaignJournal,
    CampaignStarted,
    ProposalSelected,
    StageCompleted,
    StopEvidence,
)
from opop.gpu.search.mutation import RegisteredRewrite, RewriteKind
from opop.gpu.search.surrogate import AcquisitionDecision, AcquisitionKind, AcquisitionParameters


def _campaign(store: ArtifactStore) -> CampaignContext:
    identifiers = tuple(store.add(ArtifactKind.MANIFEST, name.encode()) for name in (
        "policy", "semantic", "environment", "compiler", "backend", "input", "suite", "method",
    ))
    return CampaignContext(
        SearchContext(*identifiers),
        ALLOWED_SEEDS[0],
        OperationFamily.MATMUL,
        Architecture.H100,
        SearchSuite.TUNING,
        SearchBudget(proposals=2),
        AcquisitionParameters(AcquisitionKind.UCB, exploration=1.0, improvement=0.5, seed=17),
        (RegisteredRewrite(RewriteKind.TILE_M, 1),),
        (CandidateParameters("root", 8, 4, 2),),
    )


def _events(store: ArtifactStore) -> tuple[CampaignStarted, ProposalSelected, StageCompleted]:
    campaign = _campaign(store)
    candidate = CandidateParameters("selected", 8, 4, 2)
    proposal = ProposalId("proposal-0")
    stage_bytes = b'{"stage":"static"}'
    return (
        CampaignStarted(0, campaign),
        ProposalSelected(
            1,
            proposal,
            candidate,
            schedule_id(candidate),
            Lineage(LineageId("root"), None, 0, "registered_seed"),
            AcquisitionDecision(candidate, 1.25, schedule_id=str(schedule_id(candidate))),
        ),
        StageCompleted(2, proposal, 0, "COLD", ArtifactId("reservation-0"), sha256_id(stage_bytes), stage_bytes),
    )


def _finalization(journal: CampaignJournal) -> CampaignFinalized:
    return CampaignFinalized(
        3,
        (ProposalId("proposal-0"),),
        Counters(proposals=1),
        StopEvidence(StopReason.EXHAUSTED),
        0,
        ProposalId("proposal-0"),
        ArtifactId("state-0"),
        journal.prefix_id(),
    )


def test_campaign_journal_canonically_appends_and_fsync_finalizes(tmp_path) -> None:
    # Given a complete typed campaign event narrative.
    journal = CampaignJournal(tmp_path / "campaign.jsonl")
    events = _events(ArtifactStore(tmp_path / "objects"))

    # When each nonterminal event and the bound finalization are appended.
    for event in events:
        journal.append(event)
    finalization = journal.finalize(_finalization(journal))

    # Then strict decoding recovers canonical rows and binds their prefix.
    assert journal.records() == (*events, finalization)
    assert journal.finalization() == finalization


@pytest.mark.parametrize(
    "mutation",
    ("truncate", "blank", "malformed", "reorder", "sequence", "unknown_key", "unknown_kind", "unknown_version"),
)
def test_campaign_journal_rejects_invalid_rows(tmp_path, mutation: str) -> None:
    # Given a canonical event prefix persisted to disk.
    journal = CampaignJournal(tmp_path / "campaign.jsonl")
    for event in _events(ArtifactStore(tmp_path / "objects")):
        journal.append(event)
    lines = journal.path.read_bytes().splitlines()

    # When a required syntactic or ordering invariant is violated.
    match mutation:
        case "truncate":
            journal.path.write_bytes(b"\n".join(lines)[:-1])
        case "blank":
            journal.path.write_bytes(b"\n".join((*lines, b"")) + b"\n")
        case "malformed":
            journal.path.write_bytes(b"not-json\n")
        case "reorder":
            journal.path.write_bytes(b"\n".join((lines[1], lines[0], lines[2])) + b"\n")
        case "sequence":
            row = json.loads(lines[1])
            row["sequence"] = 9
            journal.path.write_bytes(json.dumps(row, sort_keys=True, separators=(",", ":")).encode() + b"\n")
        case "unknown_key":
            row = json.loads(lines[0])
            row["unexpected"] = True
            journal.path.write_bytes(json.dumps(row, sort_keys=True, separators=(",", ":")).encode() + b"\n")
        case "unknown_kind":
            row = json.loads(lines[0])
            row["kind"] = "Unexpected"
            journal.path.write_bytes(json.dumps(row, sort_keys=True, separators=(",", ":")).encode() + b"\n")
        case "unknown_version":
            row = json.loads(lines[0])
            row["version"] = 5
            journal.path.write_bytes(json.dumps(row, sort_keys=True, separators=(",", ":")).encode() + b"\n")
        case unreachable:
            raise AssertionError(unreachable)

    # Then strict replay decoding rejects the corrupted journal.
    with pytest.raises(JournalIntegrityError):
        journal.records()


def test_campaign_journal_rejects_duplicate_proposals_rows_after_finalization_and_tampered_prefix(tmp_path) -> None:
    # Given a finalized canonical journal.
    journal = CampaignJournal(tmp_path / "campaign.jsonl")
    started, selected, completed = _events(ArtifactStore(tmp_path / "objects"))
    journal.append(started)
    journal.append(selected)
    with pytest.raises(JournalIntegrityError):
        journal.append(ProposalSelected(2, selected.proposal_id, selected.candidate, selected.schedule_id, selected.lineage, selected.decision))
    journal.append(completed)
    journal.finalize(_finalization(journal))

    # When a row is appended after finalization or history changes under its digest.
    with pytest.raises(JournalIntegrityError):
        journal.append(completed)
    journal.path.write_bytes(journal.path.read_bytes().replace(b"proposal-0", b"proposal-x", 1))

    # Then no post-finalization or tampered history can be accepted.
    with pytest.raises(JournalIntegrityError):
        journal.finalization()


def test_campaign_journal_requires_finalization(tmp_path) -> None:
    # Given a journal with only its start event.
    journal = CampaignJournal(tmp_path / "campaign.jsonl")
    journal.append(_events(ArtifactStore(tmp_path / "objects"))[0])

    # When strict replay requests the terminal binding.
    # Then incomplete journal history is rejected.
    with pytest.raises(JournalIntegrityError):
        journal.finalization()


def test_campaign_journal_cache_returns_stale_data_under_adversarial_mtime_restoration(tmp_path) -> None:
    # Given a journal with cached records from a completed append cycle.
    journal = CampaignJournal(tmp_path / "campaign.jsonl")
    for event in _events(ArtifactStore(tmp_path / "objects")):
        journal.append(event)
    original_records = journal.records()
    original_stat = journal.path.stat()

    # When an adversarial actor mutates same-length content AND restores mtime
    # via os.utime — outside the single-writer size+mtime coherence threat model.
    content = journal.path.read_bytes()
    tampered = content.replace(b"proposal-0", b"proposal-x", 1)
    assert len(tampered) == len(content)
    journal.path.write_bytes(tampered)
    os.utime(journal.path, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))

    # Then the cache returns the pre-tamper records — the journal provides
    # best-effort external-modification detection under a single-writer
    # contract, NOT cryptographic tamper proofing. Content hashing on every
    # access would eliminate the cache speedup that is this optimization's
    # purpose.
    assert journal.records() == original_records


def _fake_stat(st_size: int, st_mtime_ns: int) -> SimpleNamespace:
    return SimpleNamespace(st_size=st_size, st_mtime_ns=st_mtime_ns, st_atime_ns=st_mtime_ns)


class _ScriptedPath:
    """Path stand-in yielding scripted stat()/read_bytes() results for TOCTOU tests."""

    def __init__(self, stats: list, reads: list) -> None:
        self._stats = list(stats)
        self._reads = list(reads)
        self._si = 0
        self._ri = 0

    def stat(self):
        v = self._stats[self._si]
        self._si += 1
        if isinstance(v, BaseException):
            raise v
        return v

    def read_bytes(self):
        v = self._reads[self._ri]
        self._ri += 1
        if isinstance(v, BaseException):
            raise v
        return v


def test_campaign_journal_lines_stabilizes_on_second_attempt(tmp_path) -> None:
    # Given a journal whose backing file is concurrently modified on the first
    # read attempt but stabilizes on the second.
    journal = CampaignJournal(tmp_path / "campaign.jsonl")
    journal.path = _ScriptedPath(
        stats=[
            _fake_stat(10, 100),
            _fake_stat(20, 200),
            _fake_stat(20, 200),
            _fake_stat(20, 200),
        ],
        reads=[b'{"v":1}\n', b'{"v":2}\n'],
    )

    # When _lines is called during the concurrent modification window.
    lines = journal._lines()

    # Then the stabilized second version is cached and returned.
    assert lines == (b'{"v":2}',)


def test_campaign_journal_lines_raises_after_three_unstable_attempts(tmp_path) -> None:
    # Given a journal whose backing file never stabilizes across three attempts.
    journal = CampaignJournal(tmp_path / "campaign.jsonl")
    journal.path = _ScriptedPath(
        stats=[
            _fake_stat(10, 100),
            _fake_stat(20, 200),
            _fake_stat(20, 200),
            _fake_stat(30, 300),
            _fake_stat(30, 300),
            _fake_stat(40, 400),
            _fake_stat(40, 400),
        ],
        reads=[b'{"v":1}\n', b'{"v":2}\n', b'{"v":3}\n'],
    )

    # When _lines is called and the file never stabilizes.
    # Then JournalIntegrityError is raised, not silent corruption.
    with pytest.raises(JournalIntegrityError, match="modified concurrently"):
        journal._lines()


def test_campaign_journal_lines_returns_empty_for_stable_absence(tmp_path) -> None:
    # Given a journal whose backing file does not exist.
    journal = CampaignJournal(tmp_path / "campaign.jsonl")
    journal.path = _ScriptedPath(
        stats=[FileNotFoundError(), FileNotFoundError(), FileNotFoundError(), FileNotFoundError()],
        reads=[],
    )

    # When _lines is called on the absent file.
    lines = journal._lines()

    # Then empty tuple is returned (stable absence), not an error.
    assert lines == ()


def test_campaign_journal_lines_recovers_from_transient_absence(tmp_path) -> None:
    # Given a journal whose file disappears on the first attempt then reappears.
    journal = CampaignJournal(tmp_path / "campaign.jsonl")
    journal.path = _ScriptedPath(
        stats=[
            FileNotFoundError(),
            _fake_stat(12, 100),
            _fake_stat(12, 100),
        ],
        reads=[b'{"v":1}\n'],
    )

    # When _lines is called during the transient absence.
    lines = journal._lines()

    # Then the file is read on the second attempt after recovery.
    assert lines == (b'{"v":1}',)


def test_campaign_journal_write_detects_concurrent_append(tmp_path, monkeypatch) -> None:
    # Given a journal with a valid event to append.
    journal = CampaignJournal(tmp_path / "campaign.jsonl")
    started = _events(ArtifactStore(tmp_path / "objects"))[0]

    # When a concurrent writer appends between pre_stat and post_stat in _write.
    returns = [_fake_stat(0, 100), _fake_stat(999, 200)]
    monkeypatch.setattr(os, "fstat", lambda fd: returns.pop(0))

    # Then JournalIntegrityError detects the concurrent modification.
    with pytest.raises(JournalIntegrityError, match="concurrent journal modification"):
        journal.append(started)
