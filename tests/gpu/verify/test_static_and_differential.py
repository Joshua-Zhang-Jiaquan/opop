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
    VerificationStatus,
)
from opop.gpu.verify import BindingMismatchError, GateRequest, admit_timing, verify_candidate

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
