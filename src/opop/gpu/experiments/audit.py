from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Final

from opop.gpu.artifacts import ArtifactStore, JournalIntegrityError
from opop.gpu.search.analytical import DeterministicAnalyticalAdapter
from opop.gpu.search.domain import Architecture, CandidateParameters, OperationFamily, SearchBudget, SearchSuite
from opop.gpu.search.identity import CampaignContext
from opop.gpu.search.journal import CampaignJournal
from opop.gpu.search.replay import CampaignReplayRequest, replay_search

from .domain import ConfigError, ENTITLEMENTS, Method, load_config
from .freeze import FrozenCampaign
from .methods import strategy_for
from .novelty import load_final_results, load_novelty_summary
from .task21 import Task21Evidence, Task21EvidenceError, load_task21_evidence

_SCHEMA: Final[str] = "opop.task22.freeze.v1"
_RECEIPT_FIELDS: Final[frozenset[str]] = frozenset({"method", "seed", "operation_family", "architecture", "entitlements", "unused", "counters", "stop_reason", "proposal_count", "stage_count", "failures", "replay_hash", "incumbent", "component_trace", "artifact_root", "journal_path", "task21_receipt_hash", "task21_selected_policy"})


@dataclass(frozen=True, slots=True)
class AuditReport:
    valid: bool
    reason: str


def _fail(reason: str) -> AuditReport:
    return AuditReport(False, reason)


def _safe(root: Path, value: str) -> Path | None:
    path = Path(value)
    if path.is_absolute() or ".." in path.parts:
        return None
    target = root / path
    try:
        target.relative_to(root)
    except ValueError:
        return None
    return target


def _manifest(frozen: FrozenCampaign) -> tuple[dict[str, str], str] | None:
    manifest, sidecar = frozen.root / "freeze-manifest.json", frozen.root / "freeze-manifest.sha256"
    if not manifest.is_file() or not sidecar.is_file():
        return None
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    if digest != frozen.manifest_hash or sidecar.read_text(encoding="ascii").strip() != digest:
        return None
    try:
        payload = json.loads(manifest.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    files = payload.get("files") if isinstance(payload, dict) and payload.get("schema") == _SCHEMA else None
    if not isinstance(files, dict) or not files or not all(isinstance(path, str) and isinstance(digest, str) for path, digest in files.items()):
        return None
    return files, digest


def _files(root: Path, expected: dict[str, str]) -> bool:
    actual = {path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()}
    if actual != set(expected) | {"freeze-manifest.json", "freeze-manifest.sha256"}:
        return False
    for relative, digest in expected.items():
        path = _safe(root, relative)
        if path is None or not path.is_file() or path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            return False
    return True


def _chronology(root: Path, receipts: dict[str, bool]) -> bool:
    path = root / "chronology.jsonl"
    try:
        rows: list[dict[str, object]] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if not isinstance(row, dict):
                return False
            rows.append(row)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return False
    if len(rows) != len(receipts) + 4 or [row.get("event") for row in rows[:1]] != ["TuningStarted"] or [row.get("event") for row in rows[-3:]] != ["AllCampaignsClosed", "PromotionClosed", "FreezeFinalized"]:
        return False
    prefix = "0" * 64
    timestamps: list[int] = []
    events: list[dict[str, object]] = []
    for sequence, row in enumerate(rows):
        digest = row.pop("event_hash", None)
        if row.get("sequence") != sequence or row.get("prefix_hash") != prefix or not isinstance(row.get("timestamp_ns"), int):
            return False
        timestamps.append(row["timestamp_ns"])
        expected = hashlib.sha256(json.dumps(row, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        if digest != expected:
            return False
        prefix, events = digest, events + [row]
    campaign = events[1:-3]
    if timestamps != sorted(timestamps) or {row.get("scope") for row in campaign} != set(receipts):
        return False
    for row in campaign:
        scope = row.get("scope")
        if not isinstance(scope, str) or row.get("event") != ("CampaignFailed" if receipts[scope] else "CampaignCompleted"):
            return False
    return True


def _receipt(root: Path, path: Path, task21: Task21Evidence) -> tuple[str, bool] | None:
    try:
        raw = path.read_bytes()
        value = json.loads(raw)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(value, dict) or set(value) != _RECEIPT_FIELDS or raw != json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8") + b"\n":
        return None
    try:
        method, seed = Method(value["method"]), value["seed"]
        family, architecture = OperationFamily(value["operation_family"]), Architecture(value["architecture"])
    except (TypeError, ValueError):
        return None
    if not isinstance(seed, int) or seed not in {17, 29, 43} or tuple(value["entitlements"]) != ENTITLEMENTS:
        return None
    scope = f"{method.value}/{seed}/{family.value}/{architecture.value}"
    campaign, journal = _safe(root, value["artifact_root"]), _safe(root, value["journal_path"])
    if campaign != root / "campaigns" / scope or journal != campaign / "journal.jsonl" or journal is None or not journal.is_file():
        return None
    trace = value["component_trace"]
    if not isinstance(trace, list) or tuple(trace[:len(strategy_for(method).components)]) != strategy_for(method).components:
        return None
    if (method is Method.FULL_AUTORESEARCH) != (value["task21_receipt_hash"] is not None and value["task21_selected_policy"] is not None):
        return None
    if method is Method.FULL_AUTORESEARCH and (value["task21_receipt_hash"] != task21.receipt_hash or value["task21_selected_policy"] != task21.selected_policy):
        return None
    try:
        from .campaign import _context, _parameters, _rewrites

        context_task21 = load_task21_evidence(root / "closure" / "task21_outer_receipt.json", root / "closure" / "task21-authoritative-evidence.json") if method is Method.FULL_AUTORESEARCH else None
        store = ArtifactStore(campaign / "objects")
        roots = (CandidateParameters("root-a", 2, 2, 1), CandidateParameters("root-b", 3, 2, 1), CandidateParameters("root-c", 524288, 2, 1))
        context = CampaignContext(_context(store, method, family, architecture, context_task21), seed, family, architecture, SearchSuite.TUNING, SearchBudget(*ENTITLEMENTS), _parameters(method, seed), _rewrites(method), roots)
        replay = replay_search(CampaignReplayRequest(CampaignJournal(journal), context, store, campaign / "cache", DeterministicAnalyticalAdapter()))
    except (JournalIntegrityError, Task21EvidenceError, ValueError):
        return None
    counters = value["counters"]
    return (scope, bool(value["failures"])) if counters == asdict(replay.counters) and value["replay_hash"] == replay.digest() else None


def _expected_scopes(root: Path) -> set[str] | None:
    config = root / "closure" / "config.yaml"
    if not config.is_file():
        return None
    try:
        parsed = load_config(config)
    except ConfigError:
        return set()
    return {f"{method.value}/{seed}/{family}/{architecture}" for method in parsed.methods for seed in parsed.seeds for family in parsed.fixture_families for architecture in parsed.architectures}


def _novelty(root: Path) -> bool:
    summary = root / "closure" / "novelty-summary.json"
    try:
        results = load_novelty_summary(summary.read_bytes())
    except (OSError, ValueError):
        return False
    artifact = root / "closure" / "final-results.json"
    if results is None:
        return not artifact.exists()
    try:
        return artifact.is_file() and load_final_results(artifact.read_bytes()) == results
    except (OSError, ValueError):
        return False


def audit_freeze(frozen: FrozenCampaign) -> AuditReport:
    found = _manifest(frozen)
    if found is None:
        return _fail("manifest mutation")
    files, _ = found
    if not _files(frozen.root, files):
        return _fail("artifact closure mutation")
    try:
        task21 = load_task21_evidence(frozen.root / "closure" / "task21_outer_receipt.json", frozen.root / "closure" / "task21-authoritative-evidence.json")
    except Task21EvidenceError:
        return _fail("Task21 evidence drift")
    entries = [_receipt(frozen.root, path, task21) for path in (frozen.root / "receipts").rglob("*.json")]
    valid_entries = [entry for entry in entries if entry is not None]
    if len(valid_entries) != len(entries) or not valid_entries:
        return _fail("receipt replay drift")
    receipts = {scope: failed for scope, failed in valid_entries}
    expected = _expected_scopes(frozen.root)
    if len(receipts) != len(entries) or (expected is not None and expected != set(receipts)):
        return _fail("campaign coverage drift")
    if not _chronology(frozen.root, receipts):
        return _fail("chronology drift")
    if not _novelty(frozen.root):
        return _fail("novelty input or verdict drift")
    return AuditReport(True, "strict replay, chronology, and closure verified")
