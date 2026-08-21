"""FA emit + static census over the tuning suite (plan todo 11).

Emit-only T2 evidence for the flash-attention generation direction: for every
tuning case the census enumerates the eligible Triton schedules, emits real
candidates through the production emission machinery, and judges each one with
``static_checks`` under the CPU degraded verdict (GPU prerequisites may be
UNAVAILABLE; nothing may FAIL). The sealed :class:`FaCensusReport` records the
rejection taxonomy — how many candidates emit, how many pass static, and which
checks fail — bound to the sealed split hash and the environment that ran it.

The census is analytical/emit-only/static evidence: under the preregistration
claim-tier cap it can never back a performance claim.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from dataclasses import asdict, dataclass
from typing import Final

from opop.gpu.backends.triton.emission import CandidateEmission, GenerationContext
from opop.gpu.backends.triton.generation import generate_sdpa_candidates
from opop.gpu.contracts import (
    CandidateMode,
    Capability,
    CapabilityMode,
    CheckStatus,
    ContentId,
    EnvironmentId,
    EnvironmentManifest,
    SemanticRegion,
    SuiteManifest,
)
from opop.gpu.evaluator import EmitOnlyExecutor
from opop.gpu.frontends import lower_sdpa
from opop.gpu.verify.checks_static import resolve_corpus_id, static_checks, static_degraded_pass

from . import fa_split

__all__ = [
    "VERDICT_EMISSION_DENIED",
    "VERDICT_STATIC_FAIL",
    "VERDICT_STATIC_PASS",
    "CandidateCensus",
    "CaseCensus",
    "CensusError",
    "CensusTotals",
    "FaCensusReport",
    "canonical_bytes",
    "default_cpu_environment",
    "run_fa_census",
    "sealed_hash",
]

VERDICT_STATIC_PASS: Final = "static_pass"
VERDICT_STATIC_FAIL: Final = "static_fail"
VERDICT_EMISSION_DENIED: Final = "emission_denied"


class CensusError(ValueError):
    """Raised when the census cannot run fail-closed (leaked split, bad input)."""


@dataclass(frozen=True, slots=True)
class CandidateCensus:
    """One emitted candidate's static outcome (rejection taxonomy row)."""

    candidate_id: str
    mode: str
    verdict: str
    failed_checks: tuple[str, ...]
    unavailable_checks: tuple[str, ...]
    emission_reason: str | None


@dataclass(frozen=True, slots=True)
class CaseCensus:
    case_id: str
    region_id: str
    candidates: tuple[CandidateCensus, ...]


@dataclass(frozen=True, slots=True)
class CensusTotals:
    cases: int
    candidates_emitted: int
    static_pass: int
    static_fail: int
    emission_denied: int
    failing_check_histogram: tuple[tuple[str, int], ...]


@dataclass(frozen=True, slots=True)
class FaCensusReport:
    split_hash: str
    environment_id: str
    target_sm: int
    cases: tuple[CaseCensus, ...]
    totals: CensusTotals


def default_cpu_environment() -> EnvironmentManifest:
    """Deterministic CPU census environment: emit-only triton, no sandbox."""
    return EnvironmentManifest(
        EnvironmentId("environment.sm89.cpu-fa-census-v1"),
        platform.python_version(),
        sys.platform,
        89,
        "none",
        "none",
        (),
        (
            Capability("triton", CapabilityMode.EMIT_ONLY),
            Capability("sandbox", CapabilityMode.UNAVAILABLE),
        ),
    )


def _candidate_census(
    emission: CandidateEmission,
    environment: EnvironmentManifest,
    suite: SuiteManifest,
    region: SemanticRegion,
    executor: EmitOnlyExecutor,
    corpus_id: ContentId,
) -> CandidateCensus:
    candidate = emission.candidate
    mode = candidate.mode
    reason = emission.reason
    reason_value = reason.value if reason is not None else None
    if mode is CandidateMode.UNAVAILABLE:
        return CandidateCensus(
            str(candidate.id), mode.value, VERDICT_EMISSION_DENIED, (), (), reason_value
        )
    checks = static_checks(region, candidate, environment, suite, executor, corpus_id)
    verdict = VERDICT_STATIC_PASS if static_degraded_pass(checks) else VERDICT_STATIC_FAIL
    return CandidateCensus(
        str(candidate.id),
        mode.value,
        verdict,
        tuple(check.name for check in checks if check.status is CheckStatus.FAIL),
        tuple(check.name for check in checks if check.status is CheckStatus.UNAVAILABLE),
        reason_value,
    )


def run_fa_census(
    environment: EnvironmentManifest,
    split: fa_split.SplitManifest,
    cases: tuple[fa_split.FaCase, ...] | None = None,
) -> FaCensusReport:
    """Run the emit + static census (fail-closed on a leaked split).

    ``cases`` defaults to the full 128-case tuning suite; a subset may be
    passed for mechanism tests — the report records exactly what was censused.
    """
    audit = fa_split.audit_split_leakage(split)
    if not audit.verdict:
        raise CensusError(f"split leakage audit failed: {audit.failed_checks}")
    if type(environment) is not EnvironmentManifest:
        raise CensusError("census requires an EnvironmentManifest")
    censused = fa_split.tuning_cases() if cases is None else cases
    if not censused:
        raise CensusError("census requires at least one case")
    suite = fa_split.tuning_suite_manifest(split)
    context = GenerationContext(environment.target_sm, environment, None)
    executor = EmitOnlyExecutor(ContentId(f"sha256:{audit.manifest_hash}"))
    case_censuses: list[CaseCensus] = []
    for case in censused:
        region = lower_sdpa(case.problem)
        emissions = generate_sdpa_candidates(case.problem, context)
        corpus_id = resolve_corpus_id(region, suite)
        case_censuses.append(
            CaseCensus(
                case.case_id,
                str(region.id),
                tuple(
                    _candidate_census(emission, environment, suite, region, executor, corpus_id)
                    for emission in emissions
                ),
            )
        )
    return FaCensusReport(
        fa_split.sealed_hash(split),
        str(environment.id),
        environment.target_sm,
        tuple(case_censuses),
        _totals(case_censuses),
    )


def _totals(cases: list[CaseCensus]) -> CensusTotals:
    emitted = sum(len(case.candidates) for case in cases)
    passed = sum(
        1
        for case in cases
        for candidate in case.candidates
        if candidate.verdict is VERDICT_STATIC_PASS
    )
    failed = sum(
        1
        for case in cases
        for candidate in case.candidates
        if candidate.verdict is VERDICT_STATIC_FAIL
    )
    denied = sum(
        1
        for case in cases
        for candidate in case.candidates
        if candidate.verdict is VERDICT_EMISSION_DENIED
    )
    histogram: dict[str, int] = {}
    for case in cases:
        for candidate in case.candidates:
            for name in candidate.failed_checks:
                histogram[name] = histogram.get(name, 0) + 1
    return CensusTotals(
        len(cases),
        emitted,
        passed,
        failed,
        denied,
        tuple(sorted(histogram.items())),
    )


def canonical_bytes(report: FaCensusReport) -> bytes:
    """Canonical (sorted, compact, newline-terminated) JSON bytes."""
    return (
        json.dumps(asdict(report), allow_nan=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")


def sealed_hash(report: FaCensusReport) -> str:
    """SHA-256 hex digest of the canonical census bytes."""
    return hashlib.sha256(canonical_bytes(report)).hexdigest()
