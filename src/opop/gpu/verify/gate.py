from __future__ import annotations

import hashlib
import hmac
import secrets
from dataclasses import dataclass
from typing import Final

from opop.gpu.contracts import (
    CheckStatus,
    ContentId,
    EnvironmentManifest,
    KernelCandidate,
    SemanticRegion,
    SuiteManifest,
    VerificationCheck,
    VerificationReport,
    VerificationReportId,
    VerificationStatus,
    content_id,
)

from ._hashing import digest_json
from .checks_differential import differential_checks, reference_digest
from .checks_static import all_pass, static_checks
from .corpus import corpus_digest
from .executor import CandidateExecutor
from opop.gpu.frontends import FrontendValidationError
from .policy import DEFAULT_TOLERANCES, TolerancePolicy, tolerance_digest
from .sanitizers import SanitizerEvidence, sanitizer_checks

_ATTESTATION_KEY: Final = secrets.token_bytes(32)


@dataclass(frozen=True, slots=True)
class GateRequest:
    region: SemanticRegion
    candidate: KernelCandidate
    environment: EnvironmentManifest
    suite: SuiteManifest
    sanitizer_evidence: tuple[SanitizerEvidence, ...]
    policy: TolerancePolicy = DEFAULT_TOLERANCES


@dataclass(frozen=True, slots=True)
class GateOutcome:
    report: VerificationReport
    report_digest: ContentId
    attestation: str
    reference_id: ContentId
    corpus_id: ContentId


def _attest(report_digest: ContentId) -> str:
    return hmac.new(_ATTESTATION_KEY, str(report_digest).encode("ascii"), hashlib.sha256).hexdigest()


def attestation_valid(report_digest: ContentId, attestation: str) -> bool:
    return hmac.compare_digest(_attest(report_digest), attestation)


def report_payload_digest(report: VerificationReport) -> ContentId:
    return digest_json(
        "opop.gpu.verify.report.payload",
        {
            "binary_id": str(report.binary_id),
            "candidate_id": str(report.candidate_id),
            "checks": [
                {"evidence_id": None if check.evidence_id is None else str(check.evidence_id), "name": check.name, "status": check.status.value}
                for check in report.checks
            ],
            "environment_id": str(report.environment_id),
            "reference_id": str(report.reference_id),
            "status": report.status.value,
            "suite_id": str(report.suite_id),
            "tolerance_id": str(report.tolerance_id),
        },
    )


def _status(checks: tuple[VerificationCheck, ...]) -> VerificationStatus:
    statuses = {check.status for check in checks}
    if CheckStatus.FAIL in statuses:
        return VerificationStatus.FAIL
    if CheckStatus.UNAVAILABLE in statuses:
        return VerificationStatus.INELIGIBLE
    return VerificationStatus.PASS


def _build_report(request: GateRequest, checks: tuple[VerificationCheck, ...], reference_id: ContentId) -> VerificationReport:
    binary_id = request.candidate.binary_id or content_id(request.candidate)
    placeholder_id = VerificationReportId("verification.pending")
    provisional = VerificationReport(
        placeholder_id,
        request.candidate.id,
        request.environment.id,
        request.suite.id,
        _status(checks),
        checks,
        reference_id,
        binary_id,
        tolerance_digest(request.policy),
    )
    payload_id = report_payload_digest(provisional)
    return VerificationReport(
        VerificationReportId(f"verification.{str(payload_id).removeprefix('sha256:')[:16]}"),
        provisional.candidate_id,
        provisional.environment_id,
        provisional.suite_id,
        provisional.status,
        provisional.checks,
        provisional.reference_id,
        provisional.binary_id,
        provisional.tolerance_id,
    )


def verify_candidate(request: GateRequest, executor: CandidateExecutor) -> GateOutcome:
    static = static_checks(request.region, request.candidate, request.environment, request.suite, executor)
    try:
        corpus_id = corpus_digest(request.region, request.suite)
    except FrontendValidationError as error:
        corpus_id = digest_json("opop.gpu.verify.corpus.invalid", {"error": str(error)})
    reference_id = ContentId(reference_digest(request.region, request.suite, request.policy)) if all_pass(static) else content_id(request.region)
    checks = static
    if all_pass(static):
        sanitizer = sanitizer_checks(request.sanitizer_evidence)
        checks += sanitizer
        if all_pass(sanitizer):
            checks += differential_checks(request.region, request.suite, request.policy, executor)
    report = _build_report(request, checks, reference_id)
    report_digest = content_id(report)
    return GateOutcome(report, report_digest, _attest(report_digest), reference_id, corpus_id)
