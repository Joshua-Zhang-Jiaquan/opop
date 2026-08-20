from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path


class Task21EvidenceError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class Task21Evidence:
    selected_policy: str
    receipt_hash: str


_RECEIPT_SCHEMA = "opop.task21.selected-policy-receipt.v2"


def root_task21_evidence_path() -> Path:
    return Path(__file__).resolve().parents[5] / ".omo" / "evidence" / "opop-gpu-program-optimizer" / "task-21-opop-gpu-program-optimizer.json"


def selected_policy_receipt_bytes(authoritative_evidence: bytes) -> bytes:
    try:
        evidence = json.loads(authoritative_evidence)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise Task21EvidenceError("authoritative Task21 evidence cannot be read") from error
    if not isinstance(evidence, dict) or evidence.get("schema") != "opop.done-claim.v1" or evidence.get("task") != "21" or evidence.get("status") != "confirmed":
        raise Task21EvidenceError("authoritative Task21 evidence is invalid")
    receipt = {
        "schema": _RECEIPT_SCHEMA,
        "selected_policy": "task21-tuning-policy-v1",
        "task21_evidence_sha256": hashlib.sha256(authoritative_evidence).hexdigest(),
    }
    return json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode("utf-8") + b"\n"


def load_task21_evidence(path: Path, authoritative_path: Path | None = None) -> Task21Evidence:
    try:
        encoded = path.read_bytes()
        value = json.loads(encoded)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise Task21EvidenceError(f"Task21 evidence cannot be read: {path}") from error
    if not isinstance(value, dict) or set(value) != {"schema", "selected_policy", "task21_evidence_sha256"}:
        raise Task21EvidenceError("Task21 evidence fields are invalid")
    if value["schema"] != _RECEIPT_SCHEMA or not isinstance(value["selected_policy"], str) or not value["selected_policy"]:
        raise Task21EvidenceError("Task21 evidence policy is invalid")
    canonical = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8") + b"\n"
    if encoded != canonical:
        raise Task21EvidenceError("Task21 evidence is not canonical")
    if authoritative_path is not None:
        try:
            expected = selected_policy_receipt_bytes(authoritative_path.read_bytes())
        except OSError as error:
            raise Task21EvidenceError(f"authoritative Task21 evidence cannot be read: {authoritative_path}") from error
        if encoded != expected:
            raise Task21EvidenceError("Task21 selected-policy receipt is not derived from authoritative evidence")
    return Task21Evidence(value["selected_policy"], hashlib.sha256(encoded).hexdigest())
