from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Final


ALLOWED_QZ_STATES: Final = frozenset({"not_configured", "not_authorized", "pass", "fail", "inconclusive"})
TASK_IDS: Final = tuple(range(1, 27))
FINAL_TASK_ID: Final = 27
KNOWN_SCHEMAS: Final = frozenset({"opop.done-claim.v1", "opop.task22.evidence.v2", "opop.task-evidence.v1"})


class EvidenceError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class Evidence:
    task: int
    path: Path
    sha256: str
    status: str
    data: dict[str, object]


def canonical_bytes(value: object) -> bytes:
    return (json.dumps(value, allow_nan=False, separators=(",", ":"), sort_keys=True) + "\n").encode("utf-8")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _mapping(value: object, label: str) -> dict[str, object]:
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise EvidenceError(f"{label} must be an object")
    return value


def _task_id(data: dict[str, object], path: Path) -> int:
    candidate = data.get("task", data.get("todo"))
    if isinstance(candidate, dict):
        candidate = candidate.get("id")
    if isinstance(candidate, str) and candidate.isdecimal():
        return int(candidate)
    if isinstance(candidate, int) and not isinstance(candidate, bool):
        return candidate
    raise EvidenceError(f"{path.name}: task id is missing or invalid")


def _status(data: dict[str, object], path: Path) -> str:
    candidate = data.get("status")
    if isinstance(candidate, str) and candidate:
        return candidate
    task = data.get("task")
    if isinstance(task, dict):
        nested = task.get("status")
        if isinstance(nested, str) and nested:
            return nested
    return "status_not_recorded"


def _schema(task: int, data: dict[str, object], path: Path) -> None:
    schema = data.get("schema")
    version = data.get("schema_version")
    if isinstance(schema, str):
        if schema not in KNOWN_SCHEMAS:
            raise EvidenceError(f"{path.name}: unknown schema {schema}")
        return
    if type(version) is int and version == 1:
        return
    if schema is None and version is None:
        return
    raise EvidenceError(f"{path.name}: schema is missing or invalid")


def _profile_states(data: dict[str, object], path: Path) -> dict[str, str]:
    profiles = _mapping(data.get("profiles"), f"{path.name}.profiles")
    if set(profiles) != {"H100", "H200"}:
        raise EvidenceError(f"{path.name}: profiles must be exactly H100 and H200")
    states: dict[str, str] = {}
    for profile in ("H100", "H200"):
        record = _mapping(profiles[profile], f"{path.name}.profiles.{profile}")
        state = record.get("state")
        if not isinstance(state, str) or state not in ALLOWED_QZ_STATES:
            raise EvidenceError(f"{path.name}: invalid terminal QZ state for {profile}")
        states[profile] = state
    return states


def load_index(artifacts: Path) -> tuple[Evidence, ...]:
    if not artifacts.is_dir():
        raise EvidenceError(f"artifact directory not found: {artifacts}")
    expected = {f"task-{task}-opop-gpu-program-optimizer.json" for task in TASK_IDS}
    final_record = f"task-{FINAL_TASK_ID}-opop-gpu-program-optimizer.json"
    found = {path.name for path in artifacts.glob("task-*-opop-gpu-program-optimizer.json")}
    unknown = sorted(found - expected - {final_record})
    if unknown:
        raise EvidenceError(f"unknown task evidence: {', '.join(unknown)}")
    missing = [str(task) for task in TASK_IDS if f"task-{task}-opop-gpu-program-optimizer.json" not in found]
    if missing:
        raise EvidenceError(f"missing task evidence: {', '.join(missing)}")
    records: list[Evidence] = []
    for expected_task in TASK_IDS:
        path = artifacts / f"task-{expected_task}-opop-gpu-program-optimizer.json"
        try:
            data = _mapping(json.loads(path.read_text(encoding="utf-8")), path.name)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise EvidenceError(f"malformed evidence: {path.name}") from error
        task = _task_id(data, path)
        if task != expected_task:
            raise EvidenceError(f"{path.name}: task id does not match filename")
        _schema(task, data, path)
        records.append(Evidence(task, path.resolve(), sha256(path), _status(data, path), data))
    if final_record in found:
        path = artifacts / final_record
        try:
            data = _mapping(json.loads(path.read_text(encoding="utf-8")), path.name)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise EvidenceError(f"malformed evidence: {path.name}") from error
        if _task_id(data, path) != FINAL_TASK_ID:
            raise EvidenceError(f"{path.name}: task id does not match filename")
        _schema(FINAL_TASK_ID, data, path)
    qz25 = _profile_states(records[24].data, records[24].path)
    qz26 = _profile_states(records[25].data, records[25].path)
    if qz25 != qz26:
        raise EvidenceError("ambiguous QZ terminal states across Tasks 25 and 26")
    return tuple(records)


def failed_commands(index: tuple[Evidence, ...]) -> list[dict[str, object]]:
    failures: list[dict[str, object]] = []
    for evidence in index:
        commands = evidence.data.get("commands", [])
        if not isinstance(commands, list):
            raise EvidenceError(f"{evidence.path.name}: commands must be an array")
        for command in commands:
            record = _mapping(command, f"{evidence.path.name}.commands")
            code = record.get("exit_code", record.get("exit"))
            if type(code) is int and code != 0:
                text = record.get("command")
                result = record.get("result", "result_not_recorded")
                if not isinstance(text, str) or not isinstance(result, str):
                    raise EvidenceError(f"{evidence.path.name}: failed command lacks command or string result")
                failures.append({"task": str(evidence.task), "command": text, "exit_code": code, "result": result})
    return failures


def report_data(index: tuple[Evidence, ...]) -> dict[str, object]:
    by_task = {evidence.task: evidence for evidence in index}
    task1 = by_task[1]
    task19 = by_task[19]
    task20 = by_task[20]
    task22 = by_task[22]
    task23 = by_task[23]
    task26 = by_task[26]
    qz = _profile_states(task26.data, task26.path)
    return {
        "schema": "opop.task27.final-report.v1",
        "evidence_root": str(task1.path.parent),
        "evidence_index": [{"task": str(item.task), "path": str(item.path), "sha256": item.sha256, "status": item.status} for item in index],
        "failed_commands": failed_commands(index),
        "states": {
            "coip_baseline": task1.status,
            "sm89": "awaiting_external_evaluator_inputs" if "awaiting" in task23.status else task23.status,
            "laces": "synthetic_only_vendor_and_gpu_blockers" if "synthetic" in task19.status else task19.status,
            "sdpa": "protocol_only_no_real_vault" if "protocol" in task20.status else task20.status,
            "task22": "synthetic_freeze_novelty_unresolved" if "synthetic" in task22.status else task22.status,
        },
        "qz_profiles": qz,
        "architectures": {
            "sm89": {"performance_rows": 0, "parity": "not_established"},
            "laces": {"performance_rows": 0, "parity": "not_established"},
            "sdpa": {"performance_rows": 0, "parity": "not_established"},
        },
        "blockers": ["no remote validation", "no primary performance rows", "novelty unresolved", "no real vault"],
    }


def ledger_data(report: dict[str, object]) -> dict[str, object]:
    index = _mapping(report["evidence_index"], "report.evidence_index") if False else report["evidence_index"]
    if not isinstance(index, list):
        raise EvidenceError("report.evidence_index must be an array")
    evidence = {str(item["task"]): item for item in index if isinstance(item, dict)}
    states = _mapping(report["states"], "report.states")
    entries: list[dict[str, str]] = []
    mappings = (("CO/IP baseline is retained with pre-existing failures reported.", "1", "/status", states["coip_baseline"]), ("SM89 awaits external evaluator inputs; parity is not established and no primary rows exist.", "23", "/status", states["sm89"]), ("LACES is synthetic-only with vendor and GPU blockers; no performance claim is made.", "19", "/status", states["laces"]), ("SDPA is protocol-only with no real vault.", "20", "/status", states["sdpa"]), ("Task22 is a synthetic freeze and novelty remains unresolved.", "22", "/status", states["task22"]))
    for sentence, task, pointer, verdict in mappings:
        source = evidence[task]
        entries.append({"text": sentence, "evidence_path": str(source["path"]), "evidence_sha256": str(source["sha256"]), "json_pointer": pointer, "verdict": str(verdict)})
    for profile in ("H100", "H200"):
        source = evidence["26"]
        state = _mapping(report["qz_profiles"], "report.qz_profiles")[profile]
        entries.append({"text": f"{profile} is {state}; it is not validated, authorized, dry-run, or submitted.", "evidence_path": str(source["path"]), "evidence_sha256": str(source["sha256"]), "json_pointer": f"/profiles/{profile}/state", "verdict": str(state)})
    return {"schema": "opop.task27.claim-ledger.v1", "entries": entries}


def markdown(report: dict[str, object], ledger: dict[str, object]) -> str:
    failures = report["failed_commands"]
    qz = _mapping(report["qz_profiles"], "report.qz_profiles")
    entries = ledger["entries"]
    if not isinstance(entries, list) or not isinstance(failures, list):
        raise EvidenceError("report ledger or failed commands must be arrays")
    lines = ["# OPOP GPU Evidence Report", "", "## Claims"]
    lines.extend(f"- {entry['text']}" for entry in entries if isinstance(entry, dict))
    lines.extend(["", "## QZ Terminal States", "| Profile | State |", "|---|---|"])
    lines.extend(f"| {profile} | {qz[profile]} |" for profile in ("H100", "H200"))
    lines.extend(["", "## Retained Failed Commands", "| Task | Command | Exit | Result |", "|---|---|---|---|"])
    lines.extend(f"| {row['task']} | {row['command']} | {row['exit_code']} | {row['result']} |" for row in failures if isinstance(row, dict))
    return "\n".join(lines) + "\n"
