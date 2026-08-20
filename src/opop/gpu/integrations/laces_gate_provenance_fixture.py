from __future__ import annotations

from typing import Final

from opop.gpu.bench import CampaignIdentity
from opop.gpu.contracts import Backend, CandidateId, CandidateMode, Capability, CapabilityMode, ContentId, DType, DispatchRule, EnvironmentId, EnvironmentManifest, KernelCandidate, LaunchSpec, MemoryPlan, OperationKind, PortfolioId, RegionKind, ResourceLimits, ResourceUsage, RuleId, ScheduleSpec, ShapeRange, SuiteCase, SuiteCaseId, SuiteId, SuiteManifest, SuitePhase, SemanticRegion
from opop.gpu.frontends import SdpaPhase, SdpaProblem, lower_sdpa
from opop.gpu.runtime.dispatch import Architecture, DispatchShape, FrozenPortfolio, GpuResourceAdapter, RuntimeEvidence, RuntimeRule, Target, decode_portfolio, encode_portfolio, optimize_portfolio
from opop.gpu.verify import GateRequest, admit_timing, verify_candidate
from opop.gpu.verify.corpus import CaseInputs
from opop.gpu.verify.executor import ExecutionArtifacts, ObservedIdentity
from opop.gpu.verify.policy import DEFAULT_TOLERANCES
from opop.gpu.verify.sanitizers import SanitizerEvidence, SanitizerKind

from .laces_gate_provenance_types import FixtureProvenanceError

_SCALAR_CONFIG: Final[dict[str, int | str | float | bool | None]] = {
    "hidden_size": 1,
    "vocab_size": 2,
}
_VOCABULARY: Final = {"a": 0, "b": 1}


def _digest(character: str) -> ContentId:
    return ContentId(f"sha256:{character * 64}")


class _FixtureExecutor:
    def identity(self) -> ObservedIdentity:
        return ObservedIdentity(Backend.TRITON, _digest("b"))

    def execute(self, region: SemanticRegion, case: SuiteCase, inputs: CaseInputs) -> ExecutionArtifacts:
        from opop.gpu.verify import reference_artifacts

        return reference_artifacts(region, case, inputs, DEFAULT_TOLERANCES)


def dispatch_fixture() -> tuple[FrozenPortfolio, bytes, DispatchShape, Target, Backend]:
    region = lower_sdpa(SdpaProblem(1, 8, 8, 2, 1, 16, DType.FP32, True, SdpaPhase.FORWARD))
    candidate = KernelCandidate(CandidateId("candidate.fixture"), region.id, 89, ScheduleSpec(Backend.TRITON, (), LaunchSpec((1, 1, 1), (32, 1, 1), 1, 1)), MemoryPlan((), 0), ResourceUsage(32, 16_384, 32), ResourceLimits(255, 101_376, 1_024), CandidateMode.EXECUTE, _digest("a"), _digest("b"))
    environment = EnvironmentManifest(EnvironmentId("environment.sm89"), "3.12", "synthetic", 89, "synthetic", "synthetic", (), (Capability("triton", CapabilityMode.EXECUTE), Capability("sandbox", CapabilityMode.EXECUTE)))
    suite = SuiteManifest(SuiteId("suite.fixture"), SuitePhase.TUNING, _digest("c"), (SuiteCase(SuiteCaseId("case.fixture"), region.id, 17),))
    sanitizers = (SanitizerEvidence(SanitizerKind.MEMCHECK, "synthetic", True, _digest("d")), SanitizerEvidence(SanitizerKind.RACECHECK, "synthetic", True, _digest("e")))
    outcome = verify_candidate(GateRequest(region, candidate, environment, suite, sanitizers), _FixtureExecutor())
    if candidate.binary_id is None:
        raise FixtureProvenanceError("fixture candidate has no binary identity")
    admission = admit_timing(outcome, candidate=candidate, environment=environment, suite=suite, region=region, policy=DEFAULT_TOLERANCES, identity=CampaignIdentity(suite.id, environment.id, Backend.TRITON, _digest("f"), candidate.binary_id))
    evidence = RuntimeEvidence(candidate, environment, suite, outcome.report, admission, outcome.report_digest, 10.0, 64, 32)
    rule = RuntimeRule(DispatchRule(RuleId("rule.fixture"), candidate.id, outcome.report.id, RegionKind.SDPA, DType.FP32, 89, (ShapeRange("S", 1, 8),), 0), OperationKind.MATMUL, ("B", "H", "S", "D"), "forward", evidence)
    target = Target(Architecture.ADA_SM89, 89)
    shape = DispatchShape(RegionKind.SDPA, OperationKind.MATMUL, DType.FP32, ("B", "H", "S", "D"), "forward", 1, 8, 8, 16, 0)
    portfolio = optimize_portfolio(PortfolioId("portfolio.fixture"), target, (shape,), (rule,), GpuResourceAdapter())
    document = encode_portfolio(portfolio)
    return decode_portfolio(document), document, shape, target, Backend.TRITON
