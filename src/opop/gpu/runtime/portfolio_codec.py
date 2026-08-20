from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TypeVar

from opop.gpu.bench import CampaignIdentity
from opop.gpu.contracts import (
    Backend,
    CandidateId,
    ContentId,
    DispatchPortfolio,
    EnvironmentId,
    EnvironmentManifest,
    KernelCandidate,
    OperationKind,
    SuiteCaseId,
    SuiteId,
    SuiteManifest,
    VerificationReport,
    VerificationReportId,
    content_id,
    decode_contract,
    encode_contract,
)
from opop.gpu.verify import TimingAdmission


class PortfolioCodecError(ValueError):
    pass


ContractT = TypeVar(
    "ContractT",
    KernelCandidate,
    EnvironmentManifest,
    SuiteManifest,
    VerificationReport,
    DispatchPortfolio,
)


@dataclass(frozen=True, slots=True)
class DecodedRuntimeBinding:
    operation: OperationKind
    layout: tuple[str, ...]
    phase: str
    candidate: KernelCandidate
    environment: EnvironmentManifest
    suite: SuiteManifest
    report: VerificationReport
    admission: TimingAdmission
    report_digest: ContentId
    latency_ns: float
    peak_memory_bytes: int
    compile_size_bytes: int


@dataclass(frozen=True, slots=True)
class DecodedPortfolio:
    architecture: str
    sm: int
    contract: DispatchPortfolio
    bindings: tuple[DecodedRuntimeBinding, ...]


def _exact(value: object, fields: frozenset[str], path: str) -> Mapping[str, object]:
    if not isinstance(value, dict) or set(value) != fields:
        raise PortfolioCodecError(f"{path} fields are not exact")
    return value


def _string(value: object, path: str) -> str:
    if not isinstance(value, str) or not value:
        raise PortfolioCodecError(f"{path} must be a non-empty string")
    return value


def _integer(value: object, path: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise PortfolioCodecError(f"{path} must be an integer")
    return value


def _number(value: object, path: str) -> float:
    if not isinstance(value, float):
        raise PortfolioCodecError(f"{path} must be a floating-point number")
    return value


def _contract(value: object, expected: type[ContractT], path: str) -> ContractT:
    contract = decode_contract(_string(value, path))
    if not isinstance(contract, expected):
        raise PortfolioCodecError(f"{path} contract kind mismatch")
    return contract


def _source_record(value: object, candidate: KernelCandidate) -> None:
    record = _exact(value, frozenset({"candidate_id", "source_id", "binary_id"}), "$.payload.bindings[].source_record")
    if candidate.source_id is None or candidate.binary_id is None:
        raise PortfolioCodecError("candidate has no sealed source or binary")
    if (record["candidate_id"], record["source_id"], record["binary_id"]) != (str(candidate.id), str(candidate.source_id), str(candidate.binary_id)):
        raise PortfolioCodecError("source record does not bind candidate, source, and binary")


def _admission(value: object, candidate: KernelCandidate, report: VerificationReport, baseline_binary_id: ContentId) -> TimingAdmission:
    record = _exact(value, frozenset({"report_id", "report_digest", "candidate_id", "source_id", "corpus_id", "reference_id", "tolerance_id", "target_sm", "suite_id", "environment_id", "backend", "baseline_binary_id", "candidate_binary_id", "case_ids"}), "$.payload.bindings[].admission")
    case_values = record["case_ids"]
    if not isinstance(case_values, list):
        raise PortfolioCodecError("$.payload.bindings[].admission.case_ids must be an array")
    if candidate.source_id is None or candidate.binary_id is None:
        raise PortfolioCodecError("candidate has no sealed source or binary")
    identity = CampaignIdentity(
        SuiteId(_string(record["suite_id"], "$.payload.bindings[].admission.suite_id")),
        EnvironmentId(
            _string(record["environment_id"], "$.payload.bindings[].admission.environment_id"),
        ),
        Backend(_string(record["backend"], "$.payload.bindings[].admission.backend")),
        ContentId(_string(record["baseline_binary_id"], "$.payload.bindings[].admission.baseline_binary_id")),
        ContentId(_string(record["candidate_binary_id"], "$.payload.bindings[].admission.candidate_binary_id")),
    )
    admission = TimingAdmission(
        VerificationReportId(
            _string(record["report_id"], "$.payload.bindings[].admission.report_id"),
        ),
        ContentId(_string(record["report_digest"], "$.payload.bindings[].admission.report_digest")),
        CandidateId(_string(record["candidate_id"], "$.payload.bindings[].admission.candidate_id")),
        ContentId(_string(record["source_id"], "$.payload.bindings[].admission.source_id")),
        ContentId(_string(record["corpus_id"], "$.payload.bindings[].admission.corpus_id")),
        ContentId(_string(record["reference_id"], "$.payload.bindings[].admission.reference_id")),
        ContentId(_string(record["tolerance_id"], "$.payload.bindings[].admission.tolerance_id")),
        _integer(record["target_sm"], "$.payload.bindings[].admission.target_sm"),
        identity,
        tuple(SuiteCaseId(_string(item, "$.payload.bindings[].admission.case_ids[]")) for item in case_values),
    )
    if (admission.report_id, admission.report_digest, admission.candidate_id, admission.source_id, admission.identity.candidate_binary_id, admission.identity.baseline_binary_id) != (report.id, content_id(report), candidate.id, candidate.source_id, candidate.binary_id, baseline_binary_id):
        raise PortfolioCodecError("admission does not bind the admitted report, candidate, source, and binary")
    return admission


def _binding(value: object) -> DecodedRuntimeBinding:
    binding = _exact(value, frozenset({"operation", "layout", "phase", "candidate", "environment", "suite", "report", "report_digest", "source_record", "baseline_binary_id", "admission", "latency_ns", "peak_memory_bytes", "compile_size_bytes"}), "$.payload.bindings[]")
    layout_values = binding["layout"]
    if not isinstance(layout_values, list):
        raise PortfolioCodecError("$.payload.bindings[].layout must be an array")
    candidate = _contract(binding["candidate"], KernelCandidate, "$.payload.bindings[].candidate")
    environment = _contract(binding["environment"], EnvironmentManifest, "$.payload.bindings[].environment")
    suite = _contract(binding["suite"], SuiteManifest, "$.payload.bindings[].suite")
    report = _contract(binding["report"], VerificationReport, "$.payload.bindings[].report")
    if not isinstance(candidate, KernelCandidate) or not isinstance(environment, EnvironmentManifest) or not isinstance(suite, SuiteManifest) or not isinstance(report, VerificationReport):
        raise PortfolioCodecError("runtime contract kind mismatch")
    _source_record(binding["source_record"], candidate)
    admission = _admission(binding["admission"], candidate, report, ContentId(_string(binding["baseline_binary_id"], "$.payload.bindings[].baseline_binary_id")))
    return DecodedRuntimeBinding(
        OperationKind(_string(binding["operation"], "$.payload.bindings[].operation")),
        tuple(_string(item, "$.payload.bindings[].layout[]") for item in layout_values),
        _string(binding["phase"], "$.payload.bindings[].phase"),
        candidate,
        environment,
        suite,
        report,
        admission,
        ContentId(_string(binding["report_digest"], "$.payload.bindings[].report_digest")),
        _number(binding["latency_ns"], "$.payload.bindings[].latency_ns"),
        _integer(binding["peak_memory_bytes"], "$.payload.bindings[].peak_memory_bytes"),
        _integer(binding["compile_size_bytes"], "$.payload.bindings[].compile_size_bytes"),
    )


def decode_runtime_portfolio(document: bytes) -> DecodedPortfolio:
    try:
        outer = json.loads(document)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise PortfolioCodecError("codec JSON is invalid") from error
    envelope = _exact(outer, frozenset({"digest", "payload"}), "$")
    payload = _exact(envelope["payload"], frozenset({"schema", "version", "target", "portfolio", "bindings"}), "$.payload")
    raw = json.dumps(payload, allow_nan=False, separators=(",", ":"), sort_keys=True).encode("utf-8")
    if hashlib.sha256(raw).hexdigest() != _string(envelope["digest"], "$.digest"):
        raise PortfolioCodecError("codec digest mismatch")
    if payload["schema"] != "opop.gpu.runtime.dispatch" or payload["version"] != 1:
        raise PortfolioCodecError("codec schema mismatch")
    target = _exact(payload["target"], frozenset({"architecture", "sm"}), "$.payload.target")
    contract = _contract(payload["portfolio"], DispatchPortfolio, "$.payload.portfolio")
    if not isinstance(contract, DispatchPortfolio):
        raise PortfolioCodecError("$.payload.portfolio contract kind mismatch")
    values = payload["bindings"]
    if not isinstance(values, list) or len(values) != len(contract.rules):
        raise PortfolioCodecError("binding count does not match portfolio rules")
    return DecodedPortfolio(_string(target["architecture"], "$.payload.target.architecture"), _integer(target["sm"], "$.payload.target.sm"), contract, tuple(_binding(value) for value in values))


def encode_runtime_binding(operation: str, layout: tuple[str, ...], phase: str, candidate: KernelCandidate, environment: EnvironmentManifest, suite: SuiteManifest, report: VerificationReport, admission: TimingAdmission, report_digest: ContentId, latency_ns: float, peak_memory_bytes: int, compile_size_bytes: int) -> dict[str, object]:
    return {
        "operation": operation,
        "layout": list(layout),
        "phase": phase,
        "candidate": encode_contract(candidate).decode("utf-8"),
        "environment": encode_contract(environment).decode("utf-8"),
        "suite": encode_contract(suite).decode("utf-8"),
        "report": encode_contract(report).decode("utf-8"),
        "report_digest": str(report_digest),
        "source_record": {"candidate_id": str(candidate.id), "source_id": str(candidate.source_id), "binary_id": str(candidate.binary_id)},
        "baseline_binary_id": str(admission.identity.baseline_binary_id),
        "admission": {"report_id": str(admission.report_id), "report_digest": str(admission.report_digest), "candidate_id": str(admission.candidate_id), "source_id": str(admission.source_id), "corpus_id": str(admission.corpus_id), "reference_id": str(admission.reference_id), "tolerance_id": str(admission.tolerance_id), "target_sm": admission.target_sm, "suite_id": str(admission.identity.suite_id), "environment_id": str(admission.identity.environment_id), "backend": admission.identity.backend.value, "baseline_binary_id": str(admission.identity.baseline_binary_id), "candidate_binary_id": str(admission.identity.candidate_binary_id), "case_ids": [str(case_id) for case_id in admission.case_ids]},
        "latency_ns": latency_ns,
        "peak_memory_bytes": peak_memory_bytes,
        "compile_size_bytes": compile_size_bytes,
    }
