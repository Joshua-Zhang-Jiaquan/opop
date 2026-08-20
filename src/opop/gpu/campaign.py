from __future__ import annotations

import argparse
import hashlib
import json
import os
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from typing import Final, Sequence


_EVIDENCE_DIRECTORY: Final = Path(__file__).resolve().parents[4] / ".omo" / "evidence" / "opop-gpu-program-optimizer"
_EXTERNAL_ENVIRONMENT: Final[tuple[str, str, str, str]] = (
    "OPOP_EXTERNAL_EVALUATOR_LAUNCHER",
    "OPOP_EXTERNAL_EVALUATOR_SIGNING_KEY",
    "OPOP_EXTERNAL_EVALUATOR_ACTIVE_LOCK",
    "OPOP_EXTERNAL_EVALUATOR_SECRET_VAULT",
)


@dataclass(frozen=True, slots=True)
class CampaignRequest:
    target: str
    vault_manifest: Path
    portfolios: Path
    laces: Path
    output: Path


class DescriptorAvailability(StrEnum):
    AVAILABLE = "available"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True, slots=True)
class ExternalDescriptors:
    launcher: bool
    signing_key: bool
    active_lock: bool
    secret_vault: bool

    @classmethod
    def absent(cls) -> ExternalDescriptors:
        return cls(False, False, False, False)

    @classmethod
    def present(cls) -> ExternalDescriptors:
        return cls(True, True, True, True)

    @classmethod
    def from_environment(cls) -> ExternalDescriptors:
        return cls(*(_descriptor(_availability(os.environ.get(name))) for name in _EXTERNAL_ENVIRONMENT))

    @property
    def complete(self) -> bool:
        return self.launcher and self.signing_key and self.active_lock and self.secret_vault


@dataclass(frozen=True, slots=True)
class Capability:
    name: str
    available: bool
    detail: str
    evidence_status: str | None = None
    evidence_sha256: str | None = None


@dataclass(frozen=True, slots=True)
class Evidence:
    valid: bool
    status: str
    sha256: str | None


@dataclass(frozen=True, slots=True)
class PreflightReport:
    schema: str
    state: str
    target: str
    vault_io: bool
    campaign_started: bool
    promotion: bool
    retry_used: bool
    rows: int
    parity: None
    novelty: None
    capabilities: tuple[Capability, ...]
    prerequisite_sha256: tuple[tuple[str, str], ...]


def _evidence(task: str) -> Path:
    return _EVIDENCE_DIRECTORY / f"task-{task}-opop-gpu-program-optimizer.json"


def _availability(value: str | None) -> DescriptorAvailability:
    match value:
        case "available":
            return DescriptorAvailability.AVAILABLE
        case "unavailable" | None:
            return DescriptorAvailability.UNAVAILABLE
        case _:
            return DescriptorAvailability.UNAVAILABLE


def _descriptor(value: bool | DescriptorAvailability) -> bool:
    if type(value) is bool:
        return value
    if type(value) is DescriptorAvailability:
        return value is DescriptorAvailability.AVAILABLE
    return False


def _load(path: Path) -> Evidence:
    try:
        raw = path.read_bytes()
        value = json.loads(raw)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return Evidence(False, "missing_or_malformed", None)
    if not isinstance(value, dict):
        return Evidence(False, "missing_or_malformed", None)
    status = value.get("status")
    if not isinstance(status, str):
        task = value.get("task")
        if isinstance(task, dict):
            status = task.get("status")
    if not isinstance(status, str):
        return Evidence(False, "missing_status", None)
    return Evidence(True, status, hashlib.sha256(raw).hexdigest())


def _capability(name: str, available: bool, detail: str, evidence: Evidence) -> Capability:
    return Capability(name, available, detail, evidence.status, evidence.sha256)


def _capabilities(request: CampaignRequest, descriptors: ExternalDescriptors) -> tuple[Capability, ...]:
    task1 = _load(_evidence("1"))
    task2 = _load(_evidence("2"))
    task7 = _load(_evidence("7"))
    task12 = _load(_evidence("12"))
    task13 = _load(_evidence("13"))
    task14 = _load(_evidence("14"))
    task19 = _load(_evidence("19"))
    task22 = _load(_evidence("22"))
    target = Capability("target_sm89", request.target == "sm89", "target_must_be_sm89")
    return (
        target,
        _capability("coip_baseline", task1.valid, "task1_evidence", task1),
        _capability("task2_environment", task2.status == "confirmed", "compatibility_stop_missing_pinned_gpu_artifact_provenance", task2),
        _capability("task7_sandbox", task7.status == "confirmed", "missing_authoritative_sandbox_evidence", task7),
        _capability("task12_verification", task12.status == "confirmed", "verification_gate", task12),
        _capability("task13_triton", task13.status == "confirmed", "emit_only_no_executable_sanitized_triton", task13),
        _capability("task14_cuda", task14.status == "confirmed", "emit_only_no_executable_sanitized_cuda", task14),
        _capability("task19_laces", task19.status == "confirmed", "external_vendor_bytes_and_real_gpu_unavailable", task19),
        _capability("task22_portfolios", task22.status == "confirmed", "real_frozen_portfolios_and_external_gpu_unavailable", task22),
        Capability("external_launcher", descriptors.launcher, "external_evaluator_launcher"),
        Capability("external_signing_key", descriptors.signing_key, "external_evaluator_signing_key"),
        Capability("external_active_lock", descriptors.active_lock, "external_evaluator_active_lock"),
        Capability("external_secret_vault", descriptors.secret_vault, "external_evaluator_secret_vault"),
    )


def _hashes() -> tuple[tuple[str, str], ...]:
    values: list[tuple[str, str]] = []
    for task in ("1", "2", "7", "12", "13", "14", "19", "20", "22"):
        path = _evidence(task)
        evidence = _load(path)
        if evidence.valid and evidence.sha256 is not None:
            values.append((path.name, evidence.sha256))
    return tuple(values)


def preflight(request: CampaignRequest, descriptors: ExternalDescriptors) -> PreflightReport:
    capabilities = _capabilities(request, descriptors)
    state = "awaiting_external_evaluator_inputs" if not descriptors.complete else "inconclusive"
    return PreflightReport(
        "opop.task23.capability-report.v1",
        state,
        request.target,
        False,
        False,
        False,
        False,
        0,
        None,
        None,
        capabilities,
        _hashes(),
    )


def _bytes(report: PreflightReport) -> bytes:
    return (json.dumps(asdict(report), allow_nan=False, separators=(",", ":"), sort_keys=True) + "\n").encode("utf-8")


def _request(arguments: argparse.Namespace) -> CampaignRequest:
    return CampaignRequest(arguments.target, arguments.vault_manifest, arguments.portfolios, arguments.laces, arguments.out)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="opop.gpu.campaign")
    commands = parser.add_subparsers(dest="command", required=True)
    evaluate = commands.add_parser("evaluate-frozen")
    evaluate.add_argument("--target", required=True)
    evaluate.add_argument("--vault-manifest", required=True, type=Path)
    evaluate.add_argument("--portfolios", required=True, type=Path)
    evaluate.add_argument("--laces", required=True, type=Path)
    evaluate.add_argument("--out", required=True, type=Path)
    arguments = parser.parse_args(argv)
    request = _request(arguments)
    report = preflight(request, ExternalDescriptors.from_environment())
    request.output.mkdir(parents=True, exist_ok=True)
    (request.output / "task-23-capability-report.json").write_bytes(_bytes(report))
    print(_bytes(report).decode("utf-8"), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
