from __future__ import annotations

from collections.abc import Iterable

from opop.gpu.contracts import (
    CandidateMode,
    CapabilityMode,
    CheckStatus,
    ContentId,
    EnvironmentManifest,
    KernelCandidate,
    RegionKind,
    SemanticRegion,
    SuiteManifest,
    TensorRole,
    VerificationCheck,
    content_id,
)
from opop.gpu.frontends import (
    FrontendValidationError,
    parse_epilogue,
    parse_laces_rwkv7,
    parse_sdpa,
)

from ._hashing import JsonValue, summary_digest
from .corpus import corpus_digest
from .executor import CandidateExecutor
from .policy import limits_for_sm


def _check(name: str, status: CheckStatus, facts: dict[str, JsonValue]) -> VerificationCheck:
    return VerificationCheck(name, status, summary_digest(name, facts))


def _capability(environment: EnvironmentManifest, name: str) -> CapabilityMode | None:
    return next((item.mode for item in environment.capabilities if item.name == name), None)


def _semantics(region: SemanticRegion) -> VerificationCheck:
    try:
        if region.kind is RegionKind.SDPA:
            parse_sdpa(region)
        elif region.kind is RegionKind.EPILOGUE_CHAIN:
            parse_epilogue(region)
        elif region.kind is RegionKind.RWKV7_RECURRENCE:
            parse_laces_rwkv7(region)
        else:
            return _check(
                "static.semantics",
                CheckStatus.FAIL,
                {"error": f"unknown region kind {region.kind!r}"},
            )
    except FrontendValidationError as error:
        return _check("static.semantics", CheckStatus.FAIL, {"error": str(error)})
    return _check("static.semantics", CheckStatus.PASS, {"region_id": str(region.id)})


def _layout(region: SemanticRegion) -> VerificationCheck:
    valid = all(
        len(tensor.layout.axes) == len(tensor.shape)
        and all(stride > 0 for stride in tensor.layout.strides)
        and all(left >= right for left, right in zip(tensor.layout.strides, tensor.layout.strides[1:], strict=False))
        for tensor in region.tensors
    )
    return _check("static.layout", CheckStatus.PASS if valid else CheckStatus.FAIL, {"valid": valid})


def _alias(region: SemanticRegion, candidate: KernelCandidate) -> VerificationCheck:
    known = {tensor.id for tensor in region.tensors}
    seen: set[str] = set()
    valid = True
    for buffer in candidate.memory_plan.buffers:
        if buffer.tensor_id not in known or buffer.tensor_id in seen:
            valid = False
        seen.add(buffer.tensor_id)
    inputs = {tensor.id for tensor in region.tensors if tensor.role is TensorRole.INPUT}
    outputs = {tensor.id for tensor in region.tensors if tensor.role is TensorRole.OUTPUT}
    valid = valid and not (inputs & outputs)
    return _check("static.alias", CheckStatus.PASS if valid else CheckStatus.FAIL, {"valid": valid})


def _resources(candidate: KernelCandidate) -> VerificationCheck:
    limits = limits_for_sm(candidate.target_sm)
    if limits is None:
        return _check("static.resources", CheckStatus.UNAVAILABLE, {"target_sm": candidate.target_sm})
    usage = candidate.resources
    valid = (
        usage.registers_per_thread <= limits.registers_per_thread
        and usage.shared_memory_bytes <= limits.shared_memory_bytes
        and usage.threads_per_block <= limits.threads_per_block
    )
    return _check(
        "static.resources",
        CheckStatus.PASS if valid else CheckStatus.FAIL,
        {
            "registers": usage.registers_per_thread,
            "shared_memory": usage.shared_memory_bytes,
            "threads": usage.threads_per_block,
            "target_sm": candidate.target_sm,
        },
    )


def resolve_corpus_id(region: SemanticRegion, suite: SuiteManifest) -> ContentId:
    """Deterministic input-corpus binding ID for (region, suite).

    Memoization seam: batch callers that judge many candidates against the SAME
    region+suite (the FA census) may compute this once and pass it to
    :func:`static_checks` instead of recomputing it per candidate.
    """
    try:
        return corpus_digest(region, suite)
    except FrontendValidationError as error:
        return summary_digest("corpus.invalid", {"error": str(error)})


def static_checks(
    region: SemanticRegion,
    candidate: KernelCandidate,
    environment: EnvironmentManifest,
    suite: SuiteManifest,
    executor: CandidateExecutor,
    corpus_id: ContentId | None = None,
) -> tuple[VerificationCheck, ...]:
    if corpus_id is None:
        corpus_id = resolve_corpus_id(region, suite)
    relevant = tuple(case for case in suite.cases if case.region_id == region.id)
    shape_valid = all(
        len(tensor.shape) == len(tensor.layout.axes)
        and all(type(dimension) is int and dimension > 0 for dimension in tensor.shape)
        for tensor in region.tensors
    )
    sm_status = CheckStatus.PASS if candidate.target_sm == environment.target_sm else CheckStatus.FAIL
    mode_status = CheckStatus.PASS if candidate.mode is CandidateMode.EXECUTE else CheckStatus.UNAVAILABLE
    sandbox_mode = _capability(environment, "sandbox")
    sandbox_status = CheckStatus.PASS if sandbox_mode is CapabilityMode.EXECUTE else CheckStatus.UNAVAILABLE
    backend_mode = _capability(environment, candidate.schedule.backend.value)
    backend_status = CheckStatus.PASS if backend_mode is CapabilityMode.EXECUTE else CheckStatus.UNAVAILABLE
    identity = executor.identity()
    identity_valid = identity.backend is candidate.schedule.backend and identity.binary_id == candidate.binary_id
    identity_status = (
        CheckStatus.UNAVAILABLE
        if candidate.binary_id is None
        else CheckStatus.PASS if identity_valid else CheckStatus.FAIL
    )
    return (
        VerificationCheck("binding.candidate", CheckStatus.PASS if candidate.region_id == region.id else CheckStatus.FAIL, content_id(candidate)),
        VerificationCheck("binding.environment", CheckStatus.PASS, content_id(environment)),
        VerificationCheck("binding.input_corpus", CheckStatus.PASS if relevant else CheckStatus.FAIL, corpus_id),
        _semantics(region),
        _check("static.shapes", CheckStatus.PASS if shape_valid else CheckStatus.FAIL, {"valid": shape_valid}),
        _layout(region),
        _alias(region, candidate),
        _resources(candidate),
        _check("capability.target_sm", sm_status, {"candidate": candidate.target_sm, "environment": environment.target_sm}),
        _check("prerequisite.candidate_mode", mode_status, {"mode": candidate.mode.value}),
        _check("prerequisite.sandbox", sandbox_status, {"mode": None if sandbox_mode is None else sandbox_mode.value}),
        _check("prerequisite.backend_capability", backend_status, {"backend": candidate.schedule.backend.value, "mode": None if backend_mode is None else backend_mode.value}),
        _check("prerequisite.backend_identity", identity_status, {"backend": identity.backend.value, "binary_id": str(identity.binary_id)}),
    )


def all_pass(checks: Iterable[VerificationCheck]) -> bool:
    return all(check.status is CheckStatus.PASS for check in checks)


def static_degraded_pass(checks: Iterable[VerificationCheck]) -> bool:
    """CPU-safe static verdict (typed degradation): no check may FAIL, and every
    check that is not a GPU prerequisite must PASS; ``prerequisite.*`` checks may
    degrade to UNAVAILABLE without failing the stage (they gate GPU execution,
    which is absent on CPU)."""
    materialized = tuple(checks)
    if not materialized:
        return False
    if any(check.status is CheckStatus.FAIL for check in materialized):
        return False
    return all(
        check.status is CheckStatus.PASS
        for check in materialized
        if not check.name.startswith("prerequisite.")
    )
