from __future__ import annotations

from dataclasses import replace

import pytest

from opop.gpu.contracts import (
    Backend,
    CheckStatus,
    MemoryBuffer,
    MemoryPlan,
    MemorySpace,
    OperationAttribute,
    ResourceLimits,
    ResourceUsage,
    VerificationCheck,
    VerificationStatus,
)
from opop.gpu.verify import BindingMismatchError, GateRequest, admit_timing, verify_candidate
from opop.gpu.verify.checks_static import resolve_corpus_id, static_checks, static_degraded_pass

from .conftest import (
    CorrectExecutor,
    GradientPerturbingExecutor,
    candidate,
    digest,
    environment,
    sanitizer_evidence,
    sdpa_region,
    suite,
)
from .test_admission import _identity


def _status(outcome: object, name: str) -> CheckStatus:
    report = outcome.report
    return next(check.status for check in report.checks if check.name == name)


@pytest.mark.parametrize("defect", ["causal", "gqa"])
def test_noncanonical_causal_and_gqa_semantics_fail_before_execution(defect: str) -> None:
    # Given a lowered graph whose mask or GQA semantics were changed after lowering.
    region = sdpa_region()
    operations = list(region.operations)
    if defect == "causal":
        operations = [operation for operation in operations if operation.id != "causal_mask"]
    else:
        qk = operations[0]
        attributes = tuple(
            OperationAttribute(attribute.name, 1) if attribute.name == "gqa_group_size" else attribute
            for attribute in qk.attributes
        )
        operations[0] = replace(qk, attributes=attributes)
    malformed = replace(region, operations=tuple(operations))
    request = GateRequest(malformed, candidate(malformed), environment(), suite(malformed), sanitizer_evidence())

    class ForbiddenExecutor(CorrectExecutor):
        def execute(self, region: object, case: object, inputs: object) -> object:
            raise AssertionError("malformed semantics must never execute")

    # When verified, then canonical semantic validation fails before candidate execution.
    outcome = verify_candidate(request, ForbiddenExecutor())
    assert outcome.report.status is VerificationStatus.FAIL
    assert _status(outcome, "static.semantics") is CheckStatus.FAIL


@pytest.mark.parametrize("defect", ["alias", "resources", "target_sm", "backend"])
def test_static_resource_identity_and_target_defects_fail_closed(defect: str) -> None:
    # Given one illegal memory, resource, target, or observed-backend fact.
    region = sdpa_region()
    kernel = candidate(region)
    manifest = environment()
    executor = CorrectExecutor()
    expected = "static.alias"
    if defect == "alias":
        first = kernel.memory_plan.buffers[0]
        duplicate = MemoryBuffer("buffer.duplicate", first.tensor_id, MemorySpace.GLOBAL, first.size_bytes, 16)
        kernel = replace(kernel, memory_plan=MemoryPlan((*kernel.memory_plan.buffers, duplicate), kernel.memory_plan.peak_bytes))
    elif defect == "resources":
        kernel = replace(kernel, resources=ResourceUsage(32, 150_000, 32), limits=ResourceLimits(255, 200_000, 1_024))
        expected = "static.resources"
    elif defect == "target_sm":
        manifest = replace(manifest, target_sm=90)
        expected = "capability.target_sm"
    else:
        expected = "prerequisite.backend_identity"

        class WrongBackendExecutor(CorrectExecutor):
            def identity(self) -> object:
                return replace(super().identity(), backend=Backend.CUDA)

        executor = WrongBackendExecutor()

    # When the gate evaluates prerequisites, then the exact defect is a hard failure.
    outcome = verify_candidate(GateRequest(region, kernel, manifest, suite(region), sanitizer_evidence()), executor)
    assert outcome.report.status is VerificationStatus.FAIL
    assert _status(outcome, expected) is CheckStatus.FAIL


def test_gradient_mismatch_and_stale_binary_are_rejected() -> None:
    # Given one numerically wrong gradient and one genuine report applied to another binary.
    region = sdpa_region()
    request = GateRequest(region, candidate(region), environment(), suite(region), sanitizer_evidence())
    gradient = verify_candidate(request, GradientPerturbingExecutor())
    passing = verify_candidate(request, CorrectExecutor())
    stale_candidate = replace(request.candidate, binary_id=digest("8"))

    # When verified or admitted, then gradient and binary drift cannot reach timing.
    assert _status(gradient, "differential.backward") is CheckStatus.FAIL
    with pytest.raises(BindingMismatchError):
        admit_timing(
            passing,
            candidate=stale_candidate,
            environment=request.environment,
            suite=request.suite,
            region=request.region,
            policy=request.policy,
            identity=replace(_identity(request), candidate_binary_id=digest("8")),
        )


def _check(name: str, status: CheckStatus) -> VerificationCheck:
    return VerificationCheck(name, status, digest("a"))


def test_static_degraded_pass_accepts_unavailable_gpu_prerequisites() -> None:
    checks = (
        _check("static.semantics", CheckStatus.PASS),
        _check("static.shapes", CheckStatus.PASS),
        _check("prerequisite.candidate_mode", CheckStatus.UNAVAILABLE),
        _check("prerequisite.sandbox", CheckStatus.UNAVAILABLE),
    )
    assert static_degraded_pass(checks) is True


def test_static_degraded_pass_rejects_any_fail() -> None:
    checks = (
        _check("static.semantics", CheckStatus.FAIL),
        _check("prerequisite.sandbox", CheckStatus.UNAVAILABLE),
    )
    assert static_degraded_pass(checks) is False


def test_static_degraded_pass_rejects_unavailable_non_prerequisite() -> None:
    assert static_degraded_pass((_check("static.semantics", CheckStatus.UNAVAILABLE),)) is False


def test_static_degraded_pass_rejects_empty() -> None:
    assert static_degraded_pass(()) is False


def test_static_checks_cached_corpus_id_matches_default() -> None:
    # Given a region, candidate, and suite judged with and without a precomputed corpus ID.
    region = sdpa_region()
    kernel = candidate(region)
    manifest = environment()
    cases = suite(region)
    executor = CorrectExecutor()

    # When judged through the memoization seam, then every check is identical.
    default = static_checks(region, kernel, manifest, cases, executor)
    cached = static_checks(
        region, kernel, manifest, cases, executor, resolve_corpus_id(region, cases)
    )
    assert default == cached
