"""Stage-capability assessment for the capability-aware evaluator (plan todo 8).

Maps an :class:`EnvironmentManifest` (plus an optional compiler) onto the
per-fidelity availability of the evaluation pipeline ``emit -> static ->
[compile -> differential -> measure]``. Every unavailable stage carries a typed
:class:`DegradationReason` — degradation is evidence, never a silent skip.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum, unique
from typing import assert_never

from opop.gpu.backends.triton.compiler import TritonCompiler
from opop.gpu.contracts import CapabilityMode, EnvironmentManifest
from opop.gpu.search.domain import Fidelity
from opop.gpu.verify import limits_for_sm

__all__ = ["DegradationReason", "StageCapability", "assess_stage_capabilities"]


@unique
class DegradationReason(StrEnum):
    TARGET_SM_UNSUPPORTED = "target_sm_unsupported"
    TRITON_UNAVAILABLE = "triton_unavailable"
    COMPILER_UNAVAILABLE = "compiler_unavailable"
    EXECUTION_UNAVAILABLE = "execution_unavailable"


@dataclass(frozen=True, slots=True)
class StageCapability:
    """Availability of one fidelity stage in one environment.

    ``reason`` is None exactly when the stage is available; an unavailable
    stage always carries its typed degradation reason.
    """

    fidelity: Fidelity
    available: bool
    reason: DegradationReason | None

    def __post_init__(self) -> None:
        if self.available and self.reason is not None:
            raise ValueError("available stage cannot carry a degradation reason")
        if not self.available and self.reason is None:
            raise ValueError("unavailable stage requires a degradation reason")


def _capability(environment: EnvironmentManifest, name: str) -> CapabilityMode | None:
    return next((item.mode for item in environment.capabilities if item.name == name), None)


def _static_reason(environment: EnvironmentManifest) -> DegradationReason | None:
    if limits_for_sm(environment.target_sm) is None:
        return DegradationReason.TARGET_SM_UNSUPPORTED
    match _capability(environment, "triton"):
        case CapabilityMode.EMIT_ONLY | CapabilityMode.EXECUTE:
            return None
        case CapabilityMode.UNAVAILABLE | None:
            return DegradationReason.TRITON_UNAVAILABLE
        case unreachable:
            assert_never(unreachable)


def assess_stage_capabilities(
    environment: EnvironmentManifest, compiler: TritonCompiler | None
) -> tuple[StageCapability, ...]:
    """Environment-level availability of every fidelity stage (fail-closed).

    STATIC needs a supported target SM plus at least EMIT_ONLY triton
    capability (source emission is CPU-safe). COMPILE additionally needs the
    EXECUTE triton capability and a compiler. MICRO/REPRESENTATIVE/FULL_TUNING
    additionally need the sandbox in EXECUTE mode (GPU execution).
    """
    static_reason = _static_reason(environment)
    triton_mode = _capability(environment, "triton")
    compile_reason = static_reason
    if compile_reason is None and triton_mode is not CapabilityMode.EXECUTE:
        compile_reason = DegradationReason.TRITON_UNAVAILABLE
    if compile_reason is None and compiler is None:
        compile_reason = DegradationReason.COMPILER_UNAVAILABLE
    execution_reason = compile_reason
    if execution_reason is None and _capability(environment, "sandbox") is not CapabilityMode.EXECUTE:
        execution_reason = DegradationReason.EXECUTION_UNAVAILABLE
    reasons = {
        Fidelity.STATIC: static_reason,
        Fidelity.COMPILE: compile_reason,
        Fidelity.MICRO: execution_reason,
        Fidelity.REPRESENTATIVE: execution_reason,
        Fidelity.FULL_TUNING: execution_reason,
    }
    return tuple(
        StageCapability(fidelity, reason is None, reason) for fidelity, reason in reasons.items()
    )
