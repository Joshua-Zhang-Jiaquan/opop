from __future__ import annotations

from dataclasses import replace
from math import prod

import torch

from opop.gpu.contracts import (
    Backend,
    CandidateId,
    CandidateMode,
    Capability,
    CapabilityMode,
    ContentId,
    DType,
    EnvironmentId,
    EnvironmentManifest,
    KernelCandidate,
    LaunchSpec,
    MemoryBuffer,
    MemoryPlan,
    MemorySpace,
    ResourceLimits,
    ResourceUsage,
    ScheduleSpec,
    SemanticRegion,
    SuiteCase,
    SuiteCaseId,
    SuiteId,
    SuiteManifest,
    SuitePhase,
)
from opop.gpu.frontends import (
    LacesRwkv7Problem,
    SdpaPhase,
    SdpaProblem,
    lower_laces_rwkv7,
    lower_sdpa,
)
from opop.gpu.verify import (
    DEFAULT_TOLERANCES,
    ExecutionArtifacts,
    ObservedIdentity,
    SanitizerEvidence,
    SanitizerKind,
    reference_artifacts,
)


def digest(character: str) -> ContentId:
    return ContentId(f"sha256:{character * 64}")


def sdpa_region() -> SemanticRegion:
    return lower_sdpa(
        SdpaProblem(1, 8, 8, 2, 1, 16, DType.FP32, True, SdpaPhase.FORWARD_BACKWARD),
    )


def rwkv_region() -> SemanticRegion:
    return lower_laces_rwkv7(LacesRwkv7Problem(1, 4, 2, 8, 8, DType.FP32, True))


def candidate(region: SemanticRegion, **changes: object) -> KernelCandidate:
    buffers = tuple(
        MemoryBuffer(
            f"buffer.{tensor.id}",
            tensor.id,
            MemorySpace.GLOBAL,
            max(4, 4 * prod(value for value in tensor.shape if isinstance(value, int))),
            16,
        )
        for tensor in region.tensors
    )
    base = KernelCandidate(
        CandidateId("candidate.synthetic"),
        region.id,
        89,
        ScheduleSpec(Backend.TRITON, (), LaunchSpec((1, 1, 1), (32, 1, 1), 1, 1)),
        MemoryPlan(buffers, sum(buffer.size_bytes for buffer in buffers)),
        ResourceUsage(32, 16_384, 32),
        ResourceLimits(255, 101_376, 1_024),
        CandidateMode.EXECUTE,
        digest("a"),
        digest("b"),
    )
    return replace(base, **changes)


def environment(**changes: object) -> EnvironmentManifest:
    base = EnvironmentManifest(
        EnvironmentId("environment.sm89"),
        "3.12",
        "synthetic-cpu",
        89,
        "synthetic",
        "synthetic",
        (),
        (
            Capability("triton", CapabilityMode.EXECUTE),
            Capability("sandbox", CapabilityMode.EXECUTE),
        ),
    )
    return replace(base, **changes)


def suite(region: SemanticRegion, **changes: object) -> SuiteManifest:
    base = SuiteManifest(
        SuiteId("suite.synthetic"),
        SuitePhase.TUNING,
        digest("c"),
        (
            SuiteCase(SuiteCaseId("case.one"), region.id, 7),
            SuiteCase(SuiteCaseId("case.two"), region.id, 11),
        ),
    )
    return replace(base, **changes)


def sanitizer_evidence() -> tuple[SanitizerEvidence, ...]:
    return (
        SanitizerEvidence(SanitizerKind.MEMCHECK, "synthetic-1", True, digest("d")),
        SanitizerEvidence(SanitizerKind.RACECHECK, "synthetic-1", True, digest("e")),
    )


class CorrectExecutor:
    def identity(self) -> ObservedIdentity:
        return ObservedIdentity(Backend.TRITON, digest("b"))

    def execute(self, region: SemanticRegion, case: SuiteCase, inputs: object) -> ExecutionArtifacts:
        return reference_artifacts(region, case, inputs, DEFAULT_TOLERANCES)


class OutputPerturbingExecutor(CorrectExecutor):
    def execute(self, region: SemanticRegion, case: SuiteCase, inputs: object) -> ExecutionArtifacts:
        result = super().execute(region, case, inputs)
        return replace(result, output=result.output + 1.0)


class TracePerturbingExecutor(CorrectExecutor):
    def execute(self, region: SemanticRegion, case: SuiteCase, inputs: object) -> ExecutionArtifacts:
        result = super().execute(region, case, inputs)
        assert result.state_trace is not None
        trace = result.state_trace.clone()
        trace[:, 2] += 1.0
        return replace(result, state_trace=trace)


class GradientPerturbingExecutor(CorrectExecutor):
    def execute(self, region: SemanticRegion, case: SuiteCase, inputs: object) -> ExecutionArtifacts:
        result = super().execute(region, case, inputs)
        assert result.gradients is not None
        gradients = (result.gradients[0] + 1.0, *result.gradients[1:])
        return replace(result, gradients=gradients)


class NonfiniteExecutor(CorrectExecutor):
    def execute(self, region: SemanticRegion, case: SuiteCase, inputs: object) -> ExecutionArtifacts:
        result = super().execute(region, case, inputs)
        output = result.output.clone()
        output.reshape(-1)[0] = torch.nan
        return replace(result, output=output)
