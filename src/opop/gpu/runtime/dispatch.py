from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from enum import StrEnum, unique
from itertools import combinations
from typing import NamedTuple, Protocol

from opop.gpu.contracts import (
    Backend, CandidateId, CandidateMode, ContentId, DType, DispatchPortfolio,
    DispatchRule, EnvironmentManifest, KernelCandidate, OperationKind, PortfolioId,
    RegionKind, SuiteManifest, VerificationReport, VerificationStatus, content_id,
    encode_contract,
)
from opop.gpu.verify import TimingAdmission
from opop.gpu.verify.admission import REQUIRED_CHECKS

from .portfolio_codec import decode_runtime_portfolio, encode_runtime_binding


class DispatchValidationError(ValueError):
    pass


@unique
class Architecture(StrEnum):
    ADA_SM89 = "ada_sm89"
    H100 = "h100"
    H200 = "h200"


@unique
class DispatchMode(StrEnum):
    BENCHMARK = "benchmark"
    NORMAL = "normal"


@dataclass(frozen=True, slots=True)
class Target:
    architecture: Architecture
    sm: int

    def __post_init__(self) -> None:
        required = {Architecture.ADA_SM89: 89, Architecture.H100: 90, Architecture.H200: 90}[self.architecture]
        if self.sm != required:
            raise DispatchValidationError("architecture does not bind this SM")


@dataclass(frozen=True, slots=True)
class DispatchShape:
    family: RegionKind
    operation: OperationKind
    dtype: DType
    layout: tuple[str, ...]
    phase: str
    batch: int
    heads: int
    sequence: int
    head_dim: int
    state_dim: int

    def __post_init__(self) -> None:
        if not self.layout or not self.phase or min(self.batch, self.heads, self.sequence, self.head_dim) < 1 or self.state_dim < 0:
            raise DispatchValidationError("shape is invalid")

    @property
    def dimensions(self) -> tuple[tuple[str, int], ...]:
        return (("B", self.batch), ("H", self.heads), ("S", self.sequence), ("D", self.head_dim), ("STATE", self.state_dim))


@dataclass(frozen=True, slots=True)
class RuntimeEvidence:
    candidate: KernelCandidate
    environment: EnvironmentManifest
    suite: SuiteManifest
    report: VerificationReport
    admission: TimingAdmission
    report_digest: ContentId
    latency_ns: float
    peak_memory_bytes: int
    compile_size_bytes: int

    def __post_init__(self) -> None:
        checks = {check.name: check for check in self.report.checks}
        coherent = (
            self.candidate.mode is CandidateMode.EXECUTE and self.candidate.source_id is not None and self.candidate.binary_id is not None
            and self.report.status is VerificationStatus.PASS and content_id(self.report) == self.report_digest
            and self.report.candidate_id == self.candidate.id and self.report.environment_id == self.environment.id
            and self.report.suite_id == self.suite.id and self.report.binary_id == self.candidate.binary_id
            and self.admission.report_id == self.report.id and self.admission.report_digest == self.report_digest and self.admission.candidate_id == self.candidate.id and self.admission.source_id == self.candidate.source_id
            and self.admission.reference_id == self.report.reference_id and self.admission.tolerance_id == self.report.tolerance_id and self.admission.target_sm == self.candidate.target_sm
            and self.admission.identity.suite_id == self.suite.id and self.admission.identity.environment_id == self.environment.id
            and self.admission.identity.backend is self.candidate.schedule.backend and self.admission.identity.candidate_binary_id == self.candidate.binary_id
            and self.candidate.target_sm == self.environment.target_sm
            and all(name in checks and checks[name].evidence_id is not None for name in REQUIRED_CHECKS)
            and checks["binding.candidate"].evidence_id == content_id(self.candidate)
            and checks["binding.environment"].evidence_id == content_id(self.environment)
            and checks["binding.input_corpus"].evidence_id == self.admission.corpus_id
        )
        if not coherent:
            raise DispatchValidationError("candidate, source, binary, report, environment, or admission binding is stale, tampered, or incomplete")
        if not math.isfinite(self.latency_ns) or self.latency_ns <= 0:
            raise DispatchValidationError("latency must be finite and positive")
        if self.peak_memory_bytes <= 0 or self.compile_size_bytes <= 0:
            raise DispatchValidationError("memory and compile size must be positive")


class GpuAnalyticalAdapter(Protocol):
    def eligible(self, evidence: RuntimeEvidence) -> bool: ...


@dataclass(frozen=True, slots=True)
class GpuResourceAdapter:
    def eligible(self, evidence: RuntimeEvidence) -> bool:
        usage, limits = evidence.candidate.resources, evidence.candidate.limits
        return usage.registers_per_thread <= limits.registers_per_thread and usage.shared_memory_bytes <= limits.shared_memory_bytes and usage.threads_per_block <= limits.threads_per_block


@dataclass(frozen=True, slots=True)
class RuntimeRule:
    rule: DispatchRule
    operation: OperationKind
    layout: tuple[str, ...]
    phase: str
    evidence: RuntimeEvidence

    def __post_init__(self) -> None:
        if not self.layout or not self.phase or self.rule.candidate_id != self.evidence.candidate.id or self.rule.verification_report_id != self.evidence.report.id:
            raise DispatchValidationError("runtime rule binding is incoherent")
        if self.rule.target_sm != self.evidence.environment.target_sm:
            raise DispatchValidationError("runtime rule target does not match evidence")

    def matches(self, shape: DispatchShape, target: Target) -> bool:
        dimensions = dict(shape.dimensions)
        return (
            self.rule.region_kind is shape.family and self.operation is shape.operation and self.rule.dtype is shape.dtype
            and self.layout == shape.layout and self.phase == shape.phase and self.rule.target_sm == target.sm
            and all(item.minimum <= dimensions.get(item.axis, -1) <= item.maximum and dimensions.get(item.axis, -1) % item.multiple_of == 0 for item in self.rule.shape_ranges)
        )


@dataclass(frozen=True, slots=True)
class FrozenPortfolio:
    target: Target
    rules: tuple[RuntimeRule, ...]
    contract: DispatchPortfolio

    def __post_init__(self) -> None:
        if not self.contract.frozen or self.contract.target_sm != self.target.sm or not self.rules:
            raise DispatchValidationError("portfolio must be frozen and target-specific")
        if tuple(rule.rule for rule in self.rules) != self.contract.rules:
            raise DispatchValidationError("portfolio contract does not replay runtime rules")


class DispatchFailure(NamedTuple):
    reason: str
    detail: str


@dataclass(frozen=True, slots=True)
class DispatchSelection:
    candidate_id: CandidateId
    reference: bool = False


def _rank(rule: RuntimeRule) -> tuple[int, int, float, str]:
    width = sum(item.maximum - item.minimum for item in rule.rule.shape_ranges)
    return (-rule.rule.priority, width, rule.evidence.latency_ns, str(rule.rule.candidate_id))


def optimize_portfolio(identifier: PortfolioId, target: Target, shapes: tuple[DispatchShape, ...], rules: tuple[RuntimeRule, ...], adapter: GpuAnalyticalAdapter, reference_fallback: CandidateId | None = None) -> FrozenPortfolio:
    eligible = tuple(sorted((rule for rule in rules if adapter.eligible(rule.evidence) and rule.rule.target_sm == target.sm), key=lambda item: str(item.rule.candidate_id)))
    if not shapes or not eligible:
        raise DispatchValidationError("declared shapes and eligible rules are required")
    candidates = tuple(candidate for count in range(1, len(eligible) + 1) for candidate in combinations(eligible, count) if all(any(rule.matches(shape, target) for rule in candidate) for shape in shapes))
    if not candidates:
        raise DispatchValidationError("declared tuning shape is uncovered")
    selected = min(candidates, key=lambda items: (len(items), sum(item.evidence.latency_ns for item in items), max(item.evidence.peak_memory_bytes for item in items), sum(item.evidence.compile_size_bytes for item in items), tuple(str(item.rule.candidate_id) for item in items)))
    ordered = tuple(sorted(selected, key=lambda item: (_rank(item), str(item.rule.id))))
    contract = DispatchPortfolio(identifier, target.sm, tuple(item.rule for item in ordered), reference_fallback, True)
    return FrozenPortfolio(target, ordered, contract)


def dispatch(portfolio: FrozenPortfolio, shape: DispatchShape, target: Target, backend: Backend, mode: DispatchMode) -> DispatchSelection | DispatchFailure:
    if portfolio.target != target:
        return DispatchFailure("architecture_mismatch", "portfolio target does not match runtime target")
    matching = tuple(rule for rule in portfolio.rules if rule.matches(shape, target))
    if matching:
        selected = min(matching, key=_rank)
        if selected.evidence.candidate.schedule.backend is backend:
            return DispatchSelection(selected.rule.candidate_id)
        return DispatchFailure("backend_mismatch", "selected rule backend does not match runtime backend")
    if mode is DispatchMode.NORMAL and portfolio.contract.reference_fallback is not None:
        return DispatchSelection(portfolio.contract.reference_fallback, True)
    return DispatchFailure("unsupported_shape", "shape is not covered by a verified rule")


def encode_portfolio(portfolio: FrozenPortfolio) -> bytes:
    bindings = [
        encode_runtime_binding(
            rule.operation.value, rule.layout, rule.phase, rule.evidence.candidate,
            rule.evidence.environment, rule.evidence.suite, rule.evidence.report,
            rule.evidence.admission, rule.evidence.report_digest, rule.evidence.latency_ns,
            rule.evidence.peak_memory_bytes, rule.evidence.compile_size_bytes,
        )
        for rule in portfolio.rules
    ]
    payload = {"schema": "opop.gpu.runtime.dispatch", "version": 1, "target": {"architecture": portfolio.target.architecture.value, "sm": portfolio.target.sm}, "portfolio": encode_contract(portfolio.contract).decode("utf-8"), "bindings": bindings}
    raw = json.dumps(payload, allow_nan=False, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return json.dumps({"digest": hashlib.sha256(raw).hexdigest(), "payload": payload}, separators=(",", ":"), sort_keys=True).encode("utf-8")


def decode_portfolio(document: bytes) -> FrozenPortfolio:
    decoded = decode_runtime_portfolio(document)
    target = Target(Architecture(decoded.architecture), decoded.sm)
    rules: list[RuntimeRule] = []
    for rule, binding in zip(decoded.contract.rules, decoded.bindings, strict=True):
        evidence = RuntimeEvidence(
            binding.candidate, binding.environment, binding.suite, binding.report,
            binding.admission, binding.report_digest, binding.latency_ns,
            binding.peak_memory_bytes, binding.compile_size_bytes,
        )
        rules.append(RuntimeRule(rule, binding.operation, binding.layout, binding.phase, evidence))
    return FrozenPortfolio(target, tuple(rules), decoded.contract)
