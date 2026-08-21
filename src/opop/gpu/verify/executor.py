from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, assert_never

import torch

from opop.gpu.contracts import Backend, ContentId, RegionKind, SemanticRegion, SuiteCase
from opop.gpu.reference import (
    EpilogueInputs,
    Rwkv7Inputs,
    SdpaInputs,
    execute_epilogue,
    execute_rwkv7,
    execute_sdpa,
)

from .corpus import CaseInputs, artifact_digest
from .policy import TolerancePolicy


@dataclass(frozen=True, slots=True)
class ExecutionArtifacts:
    output: torch.Tensor
    final_state: torch.Tensor | None = None
    state_trace: torch.Tensor | None = None
    gradients: tuple[torch.Tensor, ...] | None = None
    updated_parameters: tuple[torch.Tensor, ...] | None = None


@dataclass(frozen=True, slots=True)
class ObservedIdentity:
    backend: Backend
    binary_id: ContentId


class CandidateExecutor(Protocol):
    def identity(self) -> ObservedIdentity: ...

    def execute(self, region: SemanticRegion, case: SuiteCase, inputs: CaseInputs) -> ExecutionArtifacts: ...


def reference_artifacts(
    region: SemanticRegion,
    case: SuiteCase,
    inputs: object,
    policy: TolerancePolicy,
) -> ExecutionArtifacts:
    del case
    match region.kind:
        case RegionKind.SDPA:
            if not isinstance(inputs, SdpaInputs):
                raise TypeError("SDPA verification requires SdpaInputs")
            sdpa_result = execute_sdpa(region, inputs)
            parameters = (inputs.q, inputs.k, inputs.v)
            updates = None if sdpa_result.gradients is None else tuple(
                parameter - policy.learning_rate * gradient
                for parameter, gradient in zip(parameters, sdpa_result.gradients, strict=True)
            )
            return ExecutionArtifacts(
                sdpa_result.output,
                gradients=sdpa_result.gradients,
                updated_parameters=updates,
            )
        case RegionKind.RWKV7_RECURRENCE:
            if not isinstance(inputs, Rwkv7Inputs):
                raise TypeError("RWKV7 verification requires Rwkv7Inputs")
            rwkv7_result = execute_rwkv7(region, inputs)
            return ExecutionArtifacts(
                rwkv7_result.output,
                rwkv7_result.final_state,
                rwkv7_result.state_trace,
            )
        case RegionKind.EPILOGUE_CHAIN:
            if not isinstance(inputs, EpilogueInputs):
                raise TypeError("epilogue verification requires EpilogueInputs")
            epilogue_result = execute_epilogue(region, inputs)
            return ExecutionArtifacts(epilogue_result.output)
        case unreachable:
            assert_never(unreachable)


def execution_digest(artifacts: ExecutionArtifacts) -> ContentId:
    named = {"output": artifacts.output}
    for name, tensor in (("final_state", artifacts.final_state), ("state_trace", artifacts.state_trace)):
        if tensor is not None:
            named[name] = tensor
    for prefix, tensors in (("gradient", artifacts.gradients), ("updated_parameter", artifacts.updated_parameters)):
        if tensors is not None:
            named.update({f"{prefix}.{index}": tensor for index, tensor in enumerate(tensors)})
    return artifact_digest(named)
