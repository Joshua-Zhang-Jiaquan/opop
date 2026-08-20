from __future__ import annotations

import base64
import json
from typing import assert_never

from opop.gpu.artifacts import ArtifactId, JournalIntegrityError, canonical_json_bytes
from opop.gpu.artifacts.codec import JsonValue

from .domain import CandidateParameters, Counters, Lineage, LineageId, ProposalId, StopReason
from .identity import decode_campaign_context
from .journal import CampaignEvent, CampaignFinalized, CampaignStarted, ProposalSelected, StageCompleted, StopEvidence
from .surrogate import (
    AblationMode,
    AcquisitionDecision,
    AcquisitionKind,
    AcquisitionPhase,
    AcquisitionState,
    ObservationRecord,
)

_SCHEMA = "opop.gpu.search-campaign"
_VERSION = 4


def event_bytes(event: CampaignEvent) -> bytes:
    value: dict[str, JsonValue]
    match event:
        case CampaignStarted():
            value = {"context": json.loads(event.context.encode()), "kind": "CampaignStarted", **_header(event.sequence)}
        case ProposalSelected():
            value = {
                "acquisition_decision": _decision_value(event.decision),
                "candidate": _candidate(event.candidate), "kind": "ProposalSelected", "lineage": _lineage(event.lineage),
                "proposal_id": event.proposal_id, "schedule_id": event.schedule_id, **_header(event.sequence),
            }
        case StageCompleted():
            value = {
                "canonical_stage_bytes": base64.b64encode(event.canonical_stage_bytes).decode("ascii"), "kind": "StageCompleted",
                "proposal_id": event.proposal_id, "reservation": event.reservation, "source": event.source,
                "stage_index": event.stage_index, "stage_manifest_id": event.stage_manifest_id, **_header(event.sequence),
            }
        case CampaignFinalized():
            value = {
                "counters": _counters(event.counters), "incumbent_proposal_id": event.incumbent_proposal_id,
                "journal_id": event.journal_id, "kind": "CampaignFinalized", "proposal_ids": list(event.proposal_ids),
                "stagnation": event.stagnation, "state_id": event.state_id,
                "stop_evidence": event.stop_evidence.reason.value, **_header(event.sequence),
            }
        case unreachable:
            assert_never(unreachable)
    return bytes(canonical_json_bytes(value))


def decode_event(encoded: bytes) -> CampaignEvent:
    try:
        value = json.loads(encoded)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise JournalIntegrityError("campaign journal row is malformed JSON") from error
    if not isinstance(value, dict) or value.get("schema") != _SCHEMA or value.get("version") != _VERSION:
        raise JournalIntegrityError("campaign journal schema or version mismatch")
    kind, sequence = _text(value.get("kind"), "kind"), _integer(value.get("sequence"), "sequence")
    match kind:
        case "CampaignStarted":
            _keys(value, {"context", "kind", "schema", "sequence", "version"})
            event: CampaignEvent = CampaignStarted(sequence, decode_campaign_context(canonical_json_bytes(_mapping(value["context"], "context"))))
        case "ProposalSelected":
            _keys(value, {"acquisition_decision", "candidate", "kind", "lineage", "proposal_id", "schedule_id", "schema", "sequence", "version"})
            candidate = _candidate_from(value["candidate"])
            decision = _decision(value["acquisition_decision"])
            event = ProposalSelected(sequence, ProposalId(_text(value["proposal_id"], "proposal ID")), candidate, ArtifactId(_text(value["schedule_id"], "schedule ID")), _lineage_from(value["lineage"]), decision)
        case "StageCompleted":
            _keys(value, {"canonical_stage_bytes", "kind", "proposal_id", "reservation", "schema", "sequence", "source", "stage_index", "stage_manifest_id", "version"})
            try:
                stage_bytes = base64.b64decode(_text(value["canonical_stage_bytes"], "stage bytes"), validate=True)
            except ValueError as error:
                raise JournalIntegrityError("stage bytes are not base64") from error
            _canonical_stage(stage_bytes)
            event = StageCompleted(sequence, ProposalId(_text(value["proposal_id"], "proposal ID")), _integer(value["stage_index"], "stage index"), _text(value["source"], "source"), ArtifactId(_text(value["reservation"], "reservation")), ArtifactId(_text(value["stage_manifest_id"], "stage manifest ID")), stage_bytes)
        case "CampaignFinalized":
            _keys(value, {"counters", "incumbent_proposal_id", "journal_id", "kind", "proposal_ids", "schema", "sequence", "stagnation", "state_id", "stop_evidence", "version"})
            incumbent = value["incumbent_proposal_id"]
            event = CampaignFinalized(sequence, _proposals(value["proposal_ids"]), _counters_from(value["counters"]), StopEvidence(StopReason(_text(value["stop_evidence"], "stop evidence"))), _integer(value["stagnation"], "stagnation"), None if incumbent is None else ProposalId(_text(incumbent, "incumbent proposal ID")), ArtifactId(_text(value["state_id"], "state ID")), ArtifactId(_text(value["journal_id"], "journal ID")))
        case _:
            raise JournalIntegrityError("unknown campaign journal event kind")
    if event_bytes(event) != encoded:
        raise JournalIntegrityError("campaign journal row is not canonical")
    return event


def _header(sequence: int) -> dict[str, JsonValue]:
    return {"schema": _SCHEMA, "sequence": sequence, "version": _VERSION}


def _candidate(candidate: CandidateParameters) -> list[JsonValue]:
    return [candidate.id, candidate.tile_m, candidate.tile_n, candidate.stages]


def _candidate_from(value: JsonValue) -> CandidateParameters:
    parts = _list(value, "candidate")
    if len(parts) != 4:
        raise JournalIntegrityError("candidate field shape is invalid")
    return CandidateParameters(_text(parts[0], "candidate ID"), _integer(parts[1], "tile_m"), _integer(parts[2], "tile_n"), _integer(parts[3], "stages"))


def _decision_value(decision: AcquisitionDecision) -> dict[str, JsonValue]:
    return {
        "candidate": _candidate(decision.candidate),
        "draw_index": decision.state.draw_index,
        "kind": decision.kind.value,
        "mode": decision.mode.value,
        "observations": [[*_candidate(record.candidate), record.value] for record in decision.state.observations],
        "oom_limit": decision.state.oom_limit,
        "phase": decision.phase.value,
        "pool": [_candidate(candidate) for candidate in decision.pool],
        "schedule_id": decision.schedule_id,
        "seed": decision.seed,
        "value": decision.value,
    }


def _decision(value: JsonValue) -> AcquisitionDecision:
    mapping = _mapping(value, "acquisition decision")
    expected = {"candidate", "draw_index", "kind", "mode", "observations", "oom_limit", "phase", "pool", "schedule_id", "seed", "value"}
    if set(mapping) != expected or not isinstance(mapping["value"], (int, float)) or isinstance(mapping["value"], bool):
        raise JournalIntegrityError("acquisition decision is invalid")
    oom_limit_raw = mapping["oom_limit"]
    if oom_limit_raw is not None and (not isinstance(oom_limit_raw, int) or isinstance(oom_limit_raw, bool) or oom_limit_raw <= 0):
        raise JournalIntegrityError("acquisition oom limit must be null or a positive integer")
    oom_limit = None if oom_limit_raw is None else oom_limit_raw
    observations = tuple(_observation(item) for item in _list(mapping["observations"], "acquisition observations"))
    try:
        return AcquisitionDecision(
            _candidate_from(mapping["candidate"]),
            float(mapping["value"]),
            AcquisitionState(_integer(mapping["draw_index"], "acquisition draw index"), observations, oom_limit),
            _integer(mapping["seed"], "acquisition seed"),
            AcquisitionKind(_text(mapping["kind"], "acquisition kind")),
            AblationMode(_text(mapping["mode"], "acquisition mode")),
            AcquisitionPhase(_text(mapping["phase"], "acquisition phase")),
            tuple(_candidate_from(item) for item in _list(mapping["pool"], "acquisition pool")),
            _text(mapping["schedule_id"], "acquisition schedule ID"),
        )
    except ValueError as error:
        raise JournalIntegrityError("acquisition decision enum is invalid") from error


def _observation(value: JsonValue) -> ObservationRecord:
    parts = _list(value, "acquisition observation")
    if len(parts) != 5 or not isinstance(parts[4], (int, float)) or isinstance(parts[4], bool):
        raise JournalIntegrityError("acquisition observation is invalid")
    return ObservationRecord(_candidate_from(parts[:4]), float(parts[4]))


def _lineage(lineage: Lineage) -> list[JsonValue]:
    return [lineage.id, lineage.parent_id, lineage.generation, lineage.rewrite]


def _lineage_from(value: JsonValue) -> Lineage:
    parts = _list(value, "lineage")
    if len(parts) != 4:
        raise JournalIntegrityError("lineage field shape is invalid")
    parent = parts[1]
    return Lineage(LineageId(_text(parts[0], "lineage ID")), None if parent is None else ProposalId(_text(parent, "parent proposal ID")), _integer(parts[2], "lineage generation"), _text(parts[3], "lineage rewrite"))


def _counters(counters: Counters) -> list[JsonValue]:
    return [counters.proposals, counters.compiles, counters.micro, counters.representative, counters.full_evaluations, counters.gpu_seconds]


def _counters_from(value: JsonValue) -> Counters:
    parts = _list(value, "counters")
    if len(parts) != 6 or not isinstance(parts[5], (int, float)) or isinstance(parts[5], bool):
        raise JournalIntegrityError("counter field shape is invalid")
    return Counters(
        _integer(parts[0], "counter"),
        _integer(parts[1], "counter"),
        _integer(parts[2], "counter"),
        _integer(parts[3], "counter"),
        _integer(parts[4], "counter"),
        float(parts[5]),
    )


def _proposals(value: JsonValue) -> tuple[ProposalId, ...]:
    return tuple(ProposalId(_text(item, "proposal ID")) for item in _list(value, "proposal IDs"))


def _canonical_stage(encoded: bytes) -> None:
    try:
        parsed = json.loads(encoded)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise JournalIntegrityError("stage bytes are malformed JSON") from error
    if canonical_json_bytes(parsed) != encoded:
        raise JournalIntegrityError("stage bytes are not canonical")


def _mapping(value: JsonValue, detail: str) -> dict[str, JsonValue]:
    if not isinstance(value, dict):
        raise JournalIntegrityError(f"{detail} must be an object")
    return value


def _list(value: JsonValue, detail: str) -> list[JsonValue]:
    if not isinstance(value, list):
        raise JournalIntegrityError(f"{detail} must be a list")
    return value


def _text(value: JsonValue, detail: str) -> str:
    if not isinstance(value, str) or not value:
        raise JournalIntegrityError(f"{detail} must be nonblank text")
    return value


def _integer(value: JsonValue, detail: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise JournalIntegrityError(f"{detail} must be an integer")
    return value


def _keys(value: dict[str, JsonValue], expected: set[str]) -> None:
    if set(value) != expected:
        raise JournalIntegrityError("campaign journal row keys do not match schema")
