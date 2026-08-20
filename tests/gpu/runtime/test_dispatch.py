from __future__ import annotations

from dataclasses import replace
from math import inf

import pytest

from opop.gpu.bench import CampaignIdentity
from opop.gpu.contracts import (
    Backend,
    CandidateId,
    CandidateMode,
    Capability,
    CapabilityMode,
    ContentId,
    DType,
    DispatchRule,
    EnvironmentId,
    EnvironmentManifest,
    KernelCandidate,
    LaunchSpec,
    MemoryPlan,
    OperationKind,
    PortfolioId,
    RegionKind,
    ResourceLimits,
    ResourceUsage,
    RuleId,
    ScheduleSpec,
    ShapeRange,
    SuiteCase,
    SuiteCaseId,
    SuiteId,
    SuiteManifest,
    SuitePhase,
    SemanticRegion,
)
from opop.gpu.frontends import SdpaPhase, SdpaProblem, lower_sdpa
from opop.gpu.runtime.dispatch import (
    Architecture,
    DispatchFailure,
    DispatchMode,
    DispatchShape,
    GpuResourceAdapter,
    RuntimeEvidence,
    RuntimeRule,
    Target,
    decode_portfolio,
    dispatch,
    encode_portfolio,
    optimize_portfolio,
)
from opop.gpu.verify import GateRequest, admit_timing, verify_candidate
from opop.gpu.verify.corpus import CaseInputs
from opop.gpu.verify.executor import ExecutionArtifacts, ObservedIdentity
from opop.gpu.verify.policy import DEFAULT_TOLERANCES
from opop.gpu.verify.sanitizers import SanitizerEvidence, SanitizerKind


def _digest(character: str) -> ContentId:
    return ContentId(f"sha256:{character * 64}")


class _CorrectExecutor:
    def identity(self) -> ObservedIdentity:
        return ObservedIdentity(Backend.TRITON, _digest("b"))

    def execute(self, region: SemanticRegion, case: SuiteCase, inputs: CaseInputs) -> ExecutionArtifacts:
        from opop.gpu.verify import reference_artifacts

        return reference_artifacts(region, case, inputs, DEFAULT_TOLERANCES)


def _shape(sequence: int, *, head: int = 8) -> DispatchShape:
    return DispatchShape(RegionKind.SDPA, OperationKind.MATMUL, DType.FP32, ("B", "H", "S", "D"), "forward", 1, head, sequence, 16, 0)


def _evidence(candidate_name: str, *, binary: str = "b", latency_ns: float = 10.0, memory: int = 64, compile_size: int = 32) -> RuntimeEvidence:
    region = lower_sdpa(SdpaProblem(1, 8, 8, 2, 1, 16, DType.FP32, True, SdpaPhase.FORWARD))
    candidate = KernelCandidate(
        CandidateId(candidate_name), region.id, 89,
        ScheduleSpec(Backend.TRITON, (), LaunchSpec((1, 1, 1), (32, 1, 1), 1, 1)),
        MemoryPlan((), 0), ResourceUsage(32, 16_384, 32), ResourceLimits(255, 101_376, 1_024),
        CandidateMode.EXECUTE, _digest("a"), _digest(binary),
    )
    environment = EnvironmentManifest(
        EnvironmentId("environment.sm89"), "3.12", "synthetic", 89, "synthetic", "synthetic", (),
        (Capability("triton", CapabilityMode.EXECUTE), Capability("sandbox", CapabilityMode.EXECUTE)),
    )
    suite = SuiteManifest(SuiteId("suite.tuning"), SuitePhase.TUNING, _digest("c"), (SuiteCase(SuiteCaseId("case.one"), region.id, 17),))
    sanitizers = (
        SanitizerEvidence(SanitizerKind.MEMCHECK, "synthetic", True, _digest("d")),
        SanitizerEvidence(SanitizerKind.RACECHECK, "synthetic", True, _digest("e")),
    )
    outcome = verify_candidate(GateRequest(region, candidate, environment, suite, sanitizers), _CorrectExecutor())
    assert candidate.binary_id is not None
    identity = CampaignIdentity(suite.id, environment.id, Backend.TRITON, _digest("f"), candidate.binary_id)
    admission = admit_timing(outcome, candidate=candidate, environment=environment, suite=suite, region=region, policy=DEFAULT_TOLERANCES, identity=identity)
    return RuntimeEvidence(candidate, environment, suite, outcome.report, admission, outcome.report_digest, latency_ns, memory, compile_size)


def _rule(rule_name: str, evidence: RuntimeEvidence, minimum: int, maximum: int, *, priority: int = 0) -> RuntimeRule:
    rule = DispatchRule(RuleId(rule_name), evidence.candidate.id, evidence.report.id, RegionKind.SDPA, DType.FP32, 89, (ShapeRange("S", minimum, maximum),), priority)
    return RuntimeRule(rule, OperationKind.MATMUL, ("B", "H", "S", "D"), "forward", evidence)




def test_optimizer_selects_minimum_verified_cover_then_stable_cost_ties() -> None:
    # Given two exact-cover candidates and a slower one-rule alternative for all declared tuning shapes.
    short = _rule("rule.short", _evidence("candidate.short", latency_ns=3.0), 1, 8)
    long = _rule("rule.long", _evidence("candidate.long", latency_ns=3.0), 9, 16)
    broad = _rule("rule.broad", _evidence("candidate.broad", latency_ns=99.0), 1, 16)

    # When a portfolio is optimized without a CO/IP solver.
    portfolio = optimize_portfolio(PortfolioId("portfolio.sm89"), Target(Architecture.ADA_SM89, 89), (_shape(1), _shape(8), _shape(9), _shape(16)), (long, broad, short), GpuResourceAdapter())

    # Then cardinality wins before latency and input ordering cannot change the selected set.
    assert tuple(item.rule.candidate_id for item in portfolio.rules) == (CandidateId("candidate.broad"),)


def test_optimizer_breaks_equal_cost_cover_ties_by_canonical_candidate_id() -> None:
    # Given equal one-rule covers supplied in reverse canonical order.
    zeta = _rule("rule.zeta", _evidence("candidate.zeta"), 1, 8)
    alpha = _rule("rule.alpha", _evidence("candidate.alpha"), 1, 8)

    # When deterministic optimization evaluates the tied covers.
    portfolio = optimize_portfolio(PortfolioId("portfolio.tie"), Target(Architecture.ADA_SM89, 89), (_shape(1),), (zeta, alpha), GpuResourceAdapter())

    # Then canonical candidate identity resolves the tie independently of input order.
    assert portfolio.rules[0].rule.candidate_id == CandidateId("candidate.alpha")


def test_dispatch_resolves_overlap_boundaries_and_never_falls_back_for_benchmarks() -> None:
    # Given overlapping verified ranges with distinct priority and an explicit reference fallback.
    low = _rule("rule.low", _evidence("candidate.low", latency_ns=2.0), 1, 8, priority=1)
    high = _rule("rule.high", _evidence("candidate.high", latency_ns=9.0), 8, 16, priority=2)
    portfolio = optimize_portfolio(PortfolioId("portfolio.overlap"), Target(Architecture.ADA_SM89, 89), (_shape(1), _shape(8), _shape(16)), (high, low), GpuResourceAdapter(), reference_fallback=CandidateId("reference.sdpa"))

    # When the inclusive boundary and an unsupported final shape are dispatched.
    boundary = dispatch(portfolio, _shape(8), Target(Architecture.ADA_SM89, 89), Backend.TRITON, DispatchMode.BENCHMARK)
    unsupported = dispatch(portfolio, _shape(17), Target(Architecture.ADA_SM89, 89), Backend.TRITON, DispatchMode.BENCHMARK)

    # Then priority wins at the boundary and benchmark mode returns a typed failure rather than fallback.
    assert boundary.candidate_id == CandidateId("candidate.high")
    assert unsupported == DispatchFailure("unsupported_shape", "shape is not covered by a verified rule")


@pytest.mark.parametrize(
    ("target", "backend", "mode", "expected"),
    [
        (Target(Architecture.H100, 90), Backend.TRITON, DispatchMode.BENCHMARK, "architecture_mismatch"),
        (Target(Architecture.H200, 90), Backend.TRITON, DispatchMode.BENCHMARK, "architecture_mismatch"),
        (Target(Architecture.ADA_SM89, 89), Backend.CUDA, DispatchMode.BENCHMARK, "backend_mismatch"),
        (Target(Architecture.ADA_SM89, 89), Backend.TRITON, DispatchMode.NORMAL, "reference.sdpa"),
    ],
)
def test_dispatch_binds_architecture_backend_and_nonbenchmark_fallback(
    target: Target,
    backend: Backend,
    mode: DispatchMode,
    expected: str,
) -> None:
    # Given a single SM89 Triton rule with a distinct reference fallback.
    rule = _rule("rule.one", _evidence("candidate.one"), 1, 8)
    portfolio = optimize_portfolio(PortfolioId("portfolio.one"), Target(Architecture.ADA_SM89, 89), (_shape(1),), (rule,), GpuResourceAdapter(), reference_fallback=CandidateId("reference.sdpa"))

    # When a mismatched target/backend or a normal unsupported shape is dispatched.
    shape = _shape(1) if backend is Backend.CUDA else _shape(9)
    result = dispatch(portfolio, shape, target, backend, mode)

    # Then strict failures are typed and only non-benchmark dispatch may select the reference path.
    assert (result.reason if isinstance(result, DispatchFailure) else str(result.candidate_id)) == expected


def test_evidence_rejects_stale_binary_nonfinite_metrics_and_tampered_codec() -> None:
    # Given verified evidence whose identity is corrupted after admission and a serialized frozen portfolio.
    evidence = _evidence("candidate.valid")
    with pytest.raises(ValueError, match="binary"):
        RuntimeEvidence(replace(evidence.candidate, binary_id=_digest("9")), evidence.environment, evidence.suite, evidence.report, evidence.admission, evidence.report_digest, 1.0, 1, 1)
    with pytest.raises(ValueError, match="source"):
        RuntimeEvidence(replace(evidence.candidate, source_id=_digest("9")), evidence.environment, evidence.suite, evidence.report, evidence.admission, evidence.report_digest, 1.0, 1, 1)
    with pytest.raises(ValueError, match="latency"):
        RuntimeEvidence(evidence.candidate, evidence.environment, evidence.suite, evidence.report, evidence.admission, evidence.report_digest, inf, 1, 1)
    portfolio = optimize_portfolio(PortfolioId("portfolio.codec"), Target(Architecture.ADA_SM89, 89), (_shape(1),), (_rule("rule.codec", evidence, 1, 8),), GpuResourceAdapter())

    # When canonical bytes are replayed and then a digest is tampered.
    encoded = encode_portfolio(portfolio)
    replayed = decode_portfolio(encoded)
    tampered = encoded.replace(b'"digest":"', b'"digest":"0', 1)

    # Then replay preserves dispatch behavior and tampering is rejected before dispatch.
    assert dispatch(replayed, _shape(1), Target(Architecture.ADA_SM89, 89), Backend.TRITON, DispatchMode.BENCHMARK).candidate_id == CandidateId("candidate.valid")
    with pytest.raises(ValueError, match="digest"):
        decode_portfolio(tampered)
