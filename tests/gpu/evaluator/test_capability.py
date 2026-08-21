"""Tests for stage-capability assessment (plan todo 8): the environment-level
availability of emit -> static -> [compile -> differential -> measure] with
typed degradation reasons."""

from __future__ import annotations

import pytest

from opop.gpu.backends.triton.compiler import CompileRequest, CompileResult, CompileUnavailable
from opop.gpu.contracts import Capability, CapabilityMode, EnvironmentId, EnvironmentManifest
from opop.gpu.evaluator import DegradationReason, StageCapability, assess_stage_capabilities
from opop.gpu.search import Fidelity


class _FakeCompiler:
    def compile(self, request: CompileRequest) -> CompileResult:
        del request
        return CompileUnavailable("test compiler does not compile")


def _environment(capabilities: tuple[Capability, ...], target_sm: int = 89) -> EnvironmentManifest:
    return EnvironmentManifest(
        EnvironmentId("environment.capability"),
        "3.12",
        "synthetic-cpu",
        target_sm,
        "synthetic",
        "synthetic",
        (),
        capabilities,
    )


def _capabilities_by_stage(result: tuple[StageCapability, ...]) -> dict[Fidelity, StageCapability]:
    return {item.fidelity: item for item in result}


def test_emit_only_environment_runs_static_only() -> None:
    environment = _environment(
        (
            Capability("triton", CapabilityMode.EMIT_ONLY),
            Capability("sandbox", CapabilityMode.UNAVAILABLE),
        )
    )
    stages = _capabilities_by_stage(assess_stage_capabilities(environment, None))
    assert stages[Fidelity.STATIC].available
    assert stages[Fidelity.STATIC].reason is None
    for fidelity in (Fidelity.COMPILE, Fidelity.MICRO, Fidelity.REPRESENTATIVE, Fidelity.FULL_TUNING):
        assert not stages[fidelity].available
        assert stages[fidelity].reason is DegradationReason.TRITON_UNAVAILABLE


def test_execute_environment_with_compiler_runs_every_stage() -> None:
    environment = _environment(
        (
            Capability("triton", CapabilityMode.EXECUTE),
            Capability("sandbox", CapabilityMode.EXECUTE),
        )
    )
    stages = _capabilities_by_stage(assess_stage_capabilities(environment, _FakeCompiler()))
    assert all(stage.available and stage.reason is None for stage in stages.values())
    assert set(stages) == set(Fidelity)


def test_execute_environment_without_compiler_degrades_compile_and_beyond() -> None:
    environment = _environment(
        (
            Capability("triton", CapabilityMode.EXECUTE),
            Capability("sandbox", CapabilityMode.EXECUTE),
        )
    )
    stages = _capabilities_by_stage(assess_stage_capabilities(environment, None))
    assert stages[Fidelity.STATIC].available
    for fidelity in (Fidelity.COMPILE, Fidelity.MICRO, Fidelity.REPRESENTATIVE, Fidelity.FULL_TUNING):
        assert stages[fidelity].reason is DegradationReason.COMPILER_UNAVAILABLE


def test_missing_sandbox_degrades_execution_stages_only() -> None:
    environment = _environment(
        (
            Capability("triton", CapabilityMode.EXECUTE),
            Capability("sandbox", CapabilityMode.UNAVAILABLE),
        )
    )
    stages = _capabilities_by_stage(assess_stage_capabilities(environment, _FakeCompiler()))
    assert stages[Fidelity.STATIC].available
    assert stages[Fidelity.COMPILE].available
    for fidelity in (Fidelity.MICRO, Fidelity.REPRESENTATIVE, Fidelity.FULL_TUNING):
        assert stages[fidelity].reason is DegradationReason.EXECUTION_UNAVAILABLE


def test_unsupported_target_sm_degrades_every_stage() -> None:
    environment = _environment(
        (Capability("triton", CapabilityMode.EXECUTE),),
        target_sm=91,
    )
    stages = _capabilities_by_stage(assess_stage_capabilities(environment, _FakeCompiler()))
    assert all(stage.reason is DegradationReason.TARGET_SM_UNSUPPORTED for stage in stages.values())


def test_triton_unavailable_degrades_every_stage() -> None:
    environment = _environment((Capability("triton", CapabilityMode.UNAVAILABLE),))
    stages = _capabilities_by_stage(assess_stage_capabilities(environment, _FakeCompiler()))
    assert all(stage.reason is DegradationReason.TRITON_UNAVAILABLE for stage in stages.values())


def test_capability_assessment_is_deterministic() -> None:
    environment = _environment((Capability("triton", CapabilityMode.EMIT_ONLY),))
    assert assess_stage_capabilities(environment, None) == assess_stage_capabilities(environment, None)


@pytest.mark.parametrize(
    "available,reason",
    [(True, DegradationReason.TRITON_UNAVAILABLE), (False, None)],
)
def test_stage_capability_invariants_are_enforced(
    available: bool, reason: DegradationReason | None
) -> None:
    with pytest.raises(ValueError):
        StageCapability(Fidelity.STATIC, available, reason)
