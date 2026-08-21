from __future__ import annotations

import math
from collections.abc import Iterable
from typing import assert_never

import torch

from opop.gpu.contracts import (
    CheckStatus,
    DType,
    RegionKind,
    SemanticRegion,
    SuiteManifest,
    VerificationCheck,
)
from opop.gpu.frontends import SdpaPhase, parse_epilogue, parse_laces_rwkv7, parse_sdpa

from ._hashing import JsonValue, digest_json
from .corpus import case_inputs
from .executor import CandidateExecutor, ExecutionArtifacts, execution_digest, reference_artifacts
from .policy import TolerancePolicy, ToleranceSpec


def _dtype(region: SemanticRegion) -> DType:
    match region.kind:
        case RegionKind.SDPA:
            return parse_sdpa(region).dtype
        case RegionKind.EPILOGUE_CHAIN:
            return parse_epilogue(region).dtype
        case RegionKind.RWKV7_RECURRENCE:
            return parse_laces_rwkv7(region).dtype
        case unreachable:
            assert_never(unreachable)


def _compare(left: torch.Tensor, right: torch.Tensor, tolerance: ToleranceSpec) -> tuple[bool, JsonValue]:
    difference = (left.float() - right.float()).abs()
    maximum = 0.0 if difference.numel() == 0 else float(difference.max().item())
    encoded_maximum: JsonValue = maximum if math.isfinite(maximum) else "nonfinite"
    return bool(torch.allclose(left, right, rtol=tolerance.rtol, atol=tolerance.atol)), encoded_maximum


def _tuples(
    candidates: tuple[torch.Tensor, ...] | None,
    references: tuple[torch.Tensor, ...] | None,
    tolerance: ToleranceSpec,
) -> tuple[CheckStatus, list[JsonValue]]:
    if candidates is None or references is None or len(candidates) != len(references):
        return CheckStatus.UNAVAILABLE, []
    results = [_compare(candidate, reference, tolerance) for candidate, reference in zip(candidates, references, strict=True)]
    return (CheckStatus.PASS if all(result[0] for result in results) else CheckStatus.FAIL), [result[1] for result in results]


def _check(name: str, status: CheckStatus, observations: list[JsonValue]) -> VerificationCheck:
    return VerificationCheck(name, status, digest_json(f"opop.gpu.verify.{name}", observations))


def _all_tensors(artifacts: ExecutionArtifacts) -> Iterable[torch.Tensor]:
    yield artifacts.output
    for tensor in (artifacts.final_state, artifacts.state_trace):
        if tensor is not None:
            yield tensor
    for tensors in (artifacts.gradients, artifacts.updated_parameters):
        if tensors is not None:
            yield from tensors


def differential_checks(
    region: SemanticRegion,
    suite: SuiteManifest,
    policy: TolerancePolicy,
    executor: CandidateExecutor,
) -> tuple[VerificationCheck, ...]:
    dtype = _dtype(region)
    output_tolerance = policy.output[dtype]
    gradient_tolerance = policy.gradient[dtype]
    forward: list[JsonValue] = []
    states: list[JsonValue] = []
    backward: list[JsonValue] = []
    updates: list[JsonValue] = []
    replay: list[JsonValue] = []
    finite: list[JsonValue] = []
    forward_status = state_status = backward_status = update_status = CheckStatus.PASS
    replay_status = finite_status = CheckStatus.PASS
    relevant = tuple(case for case in suite.cases if case.region_id == region.id)
    for case in relevant:
        inputs = case_inputs(region, case)
        reference = reference_artifacts(region, case, inputs, policy)
        candidate = executor.execute(region, case, inputs)
        repeated = executor.execute(region, case, inputs)
        ok, maximum = _compare(candidate.output, reference.output, output_tolerance)
        forward.append({"case": str(case.id), "max_abs": maximum})
        if not ok:
            forward_status = CheckStatus.FAIL
        replay.append({"case": str(case.id), "first": str(execution_digest(candidate)), "second": str(execution_digest(repeated))})
        if execution_digest(candidate) != execution_digest(repeated):
            replay_status = CheckStatus.FAIL
        candidate_finite = all(bool(torch.isfinite(tensor).all()) for tensor in _all_tensors(candidate))
        reference_finite = all(bool(torch.isfinite(tensor).all()) for tensor in _all_tensors(reference))
        finite.append({"candidate": candidate_finite, "case": str(case.id), "reference": reference_finite})
        if not reference_finite:
            finite_status = CheckStatus.UNAVAILABLE
        elif not candidate_finite:
            finite_status = CheckStatus.FAIL
        if region.kind is RegionKind.RWKV7_RECURRENCE:
            if candidate.final_state is None or candidate.state_trace is None or reference.final_state is None or reference.state_trace is None:
                state_status = CheckStatus.UNAVAILABLE
            else:
                final_ok, final_diff = _compare(candidate.final_state, reference.final_state, output_tolerance)
                trace_ok, trace_diff = _compare(candidate.state_trace, reference.state_trace, output_tolerance)
                states.append({"case": str(case.id), "final": final_diff, "trace": trace_diff})
                if not final_ok or not trace_ok:
                    state_status = CheckStatus.FAIL
        if region.kind is RegionKind.SDPA and parse_sdpa(region).phase is SdpaPhase.FORWARD_BACKWARD:
            status, observations = _tuples(candidate.gradients, reference.gradients, gradient_tolerance)
            backward.extend(observations)
            if status is not CheckStatus.PASS:
                backward_status = status
            status, observations = _tuples(candidate.updated_parameters, reference.updated_parameters, gradient_tolerance)
            updates.extend(observations)
            if status is not CheckStatus.PASS:
                update_status = status
    checks = [
        _check("differential.forward", forward_status, forward),
        _check("replay.deterministic", replay_status, replay),
        _check("numeric.finite", finite_status, finite),
    ]
    if region.kind is RegionKind.RWKV7_RECURRENCE:
        checks.append(_check("differential.state", state_status, states))
    if region.kind is RegionKind.SDPA and parse_sdpa(region).phase is SdpaPhase.FORWARD_BACKWARD:
        checks.extend((_check("differential.backward", backward_status, backward), _check("differential.optimizer_step", update_status, updates)))
    return tuple(checks)


def reference_digest(region: SemanticRegion, suite: SuiteManifest, policy: TolerancePolicy) -> str:
    values: list[JsonValue] = [
        {"case": str(case.id), "artifacts": str(execution_digest(reference_artifacts(region, case, case_inputs(region, case), policy)))}
        for case in suite.cases
        if case.region_id == region.id
    ]
    return str(digest_json("opop.gpu.verify.reference", values))
