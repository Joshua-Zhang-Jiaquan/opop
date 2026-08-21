from __future__ import annotations

from dataclasses import dataclass

from opop.gpu.bench import CampaignIdentity
from opop.gpu.contracts import (
    CandidateId,
    CandidateMode,
    CapabilityMode,
    ContentId,
    DispatchRule,
    EnvironmentManifest,
    KernelCandidate,
    RegionKind,
    RuleId,
    SemanticRegion,
    SuiteCaseId,
    SuiteManifest,
    VerificationReportId,
    VerificationStatus,
    content_id,
)
from opop.gpu.frontends import SdpaPhase, parse_sdpa

from .checks_differential import reference_digest
from .corpus import corpus_digest
from .errors import (
    AdmissionIdentityError,
    BindingMismatchError,
    EvidenceMissingError,
    MissingRequiredCheckError,
    ReportForgedError,
    ReportNotPassingError,
    ReportTamperedError,
)
from .gate import GateOutcome, attestation_valid, report_payload_digest
from .policy import TolerancePolicy, tolerance_digest

REQUIRED_CHECKS = frozenset(
    {
        "binding.candidate", "binding.environment", "binding.input_corpus",
        "static.semantics", "static.shapes", "static.layout", "static.alias", "static.resources",
        "capability.target_sm", "prerequisite.candidate_mode", "prerequisite.sandbox",
        "prerequisite.backend_capability", "prerequisite.backend_identity",
        "evidence.sanitizer_memcheck", "evidence.sanitizer_racecheck",
        "differential.forward", "replay.deterministic", "numeric.finite",
    },
)


@dataclass(frozen=True, slots=True)
class TimingAdmission:
    report_id: VerificationReportId
    report_digest: ContentId
    candidate_id: CandidateId
    source_id: ContentId
    corpus_id: ContentId
    reference_id: ContentId
    tolerance_id: ContentId
    target_sm: int
    identity: CampaignIdentity
    case_ids: tuple[SuiteCaseId, ...]


@dataclass(frozen=True, slots=True)
class PromotionAdmission:
    report_id: VerificationReportId
    report_digest: ContentId
    rule_id: RuleId


def required_checks_for(region: SemanticRegion) -> frozenset[str]:
    names = set(REQUIRED_CHECKS)
    if region.kind is RegionKind.RWKV7_RECURRENCE:
        names.add("differential.state")
    elif region.kind is RegionKind.SDPA and parse_sdpa(region).phase is SdpaPhase.FORWARD_BACKWARD:
        names.update(("differential.backward", "differential.optimizer_step"))
    return frozenset(names)


def _binding(actual: str, expected: str, name: str) -> None:
    if actual != expected:
        raise BindingMismatchError(name, expected, actual)


def _verify_report(
    outcome: GateOutcome,
    candidate: KernelCandidate,
    environment: EnvironmentManifest,
    suite: SuiteManifest,
    region: SemanticRegion,
    policy: TolerancePolicy,
) -> None:
    report = outcome.report
    if content_id(report) != outcome.report_digest:
        raise ReportTamperedError("verification report digest mismatch")
    if not attestation_valid(outcome.report_digest, outcome.attestation):
        raise ReportForgedError("verification outcome was not produced by this process")
    if report.status is not VerificationStatus.PASS:
        raise ReportNotPassingError(f"verification status is {report.status.value}")
    by_name = {check.name: check for check in report.checks}
    for name in required_checks_for(region):
        if name not in by_name:
            raise MissingRequiredCheckError(name)
        if by_name[name].evidence_id is None:
            raise EvidenceMissingError(name)
    _binding(str(by_name["binding.candidate"].evidence_id), str(content_id(candidate)), "candidate")
    _binding(str(by_name["binding.environment"].evidence_id), str(content_id(environment)), "environment")
    _binding(str(by_name["binding.input_corpus"].evidence_id), str(corpus_digest(region, suite)), "corpus")
    _binding(str(report.reference_id), reference_digest(region, suite, policy), "reference")
    _binding(str(report.tolerance_id), str(tolerance_digest(policy)), "tolerance")
    backend_mode = next((item.mode for item in environment.capabilities if item.name == candidate.schedule.backend.value), None)
    coherent = (
        report.candidate_id == candidate.id
        and report.binary_id == candidate.binary_id
        and report.suite_id == suite.id
        and report.environment_id == environment.id
        and candidate.region_id == region.id
        and candidate.mode is CandidateMode.EXECUTE
        and backend_mode is CapabilityMode.EXECUTE
    )
    if not coherent:
        raise AdmissionIdentityError("verification identity is incoherent")


def admit_timing(
    outcome: GateOutcome,
    *,
    candidate: KernelCandidate,
    environment: EnvironmentManifest,
    suite: SuiteManifest,
    region: SemanticRegion,
    policy: TolerancePolicy,
    identity: CampaignIdentity,
) -> TimingAdmission:
    _verify_report(outcome, candidate, environment, suite, region, policy)
    coherent = (
        identity.candidate_binary_id == candidate.binary_id
        and identity.suite_id == suite.id
        and identity.environment_id == environment.id
        and identity.backend is candidate.schedule.backend
    )
    if not coherent:
        raise AdmissionIdentityError("timing campaign identity is incoherent")
    cases = tuple(case.id for case in suite.cases if case.region_id == region.id)
    if candidate.source_id is None:
        raise AdmissionIdentityError("timing candidate has no sealed source")
    return TimingAdmission(
        outcome.report.id, outcome.report_digest, candidate.id, candidate.source_id,
        outcome.corpus_id, outcome.report.reference_id, outcome.report.tolerance_id,
        candidate.target_sm, identity, cases,
    )


def admit_promotion(
    outcome: GateOutcome,
    rule: DispatchRule,
    *,
    candidate: KernelCandidate,
    environment: EnvironmentManifest,
    suite: SuiteManifest,
    region: SemanticRegion,
    policy: TolerancePolicy,
) -> PromotionAdmission:
    _verify_report(outcome, candidate, environment, suite, region, policy)
    recomputed_id = f"verification.{str(report_payload_digest(outcome.report)).removeprefix('sha256:')[:16]}"
    coherent = (
        recomputed_id == outcome.report.id
        and rule.verification_report_id == outcome.report.id
        and rule.candidate_id == candidate.id
        and rule.target_sm == candidate.target_sm == environment.target_sm
        and rule.region_kind is region.kind
    )
    if not coherent:
        raise AdmissionIdentityError("promotion rule identity is incoherent")
    return PromotionAdmission(outcome.report.id, outcome.report_digest, rule.id)
