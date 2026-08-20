from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum, unique
from typing import assert_never

from opop.gpu.contracts import CapabilityMode

from . import _watchdog
from ._argv import build_bwrap_argv
from ._capability import (
    BinaryMetadata,
    CapabilityReason,
    CapabilityStatus,
    HostLayout,
    SandboxApproval,
    SandboxRuntime,
    assess_capability,
    classify_bwrap_binary,
)
from ._protocol import (
    ProbeCase,
    ProbeParameters,
    SandboxRequest,
    SandboxRequestError,
    TemplateId,
    parse_request,
)
from ._watchdog import ProcessCapture, ProcessStatus, ResourcePolicy


@unique
class SandboxStatus(StrEnum):
    COMPLETED = "completed"
    UNAVAILABLE = "unavailable"
    OUTPUT_LIMIT = "output_limit"
    TIMEOUT = "timeout"
    WORKER_FAILURE = "worker_failure"


@dataclass(frozen=True, slots=True)
class SandboxOutcome:
    mode: CapabilityMode
    status: SandboxStatus
    reason: CapabilityReason | None
    returncode: int | None
    stdout: bytes
    stderr: bytes


_invoke_bubblewrap = _watchdog.invoke_bubblewrap


def run_sandbox(request: SandboxRequest, runtime: SandboxRuntime) -> SandboxOutcome:
    capability = assess_capability(runtime)
    if capability.mode is CapabilityMode.EMIT_ONLY:
        return SandboxOutcome(
            CapabilityMode.EMIT_ONLY,
            SandboxStatus.UNAVAILABLE,
            capability.reason,
            None,
            b"",
            b"",
        )
    capture = _invoke_bubblewrap(build_bwrap_argv(request, runtime.host, runtime.policy), runtime.policy)
    match capture.status:
        case ProcessStatus.COMPLETED if capture.returncode == 0:
            return SandboxOutcome(
                CapabilityMode.EXECUTE,
                SandboxStatus.COMPLETED,
                None,
                capture.returncode,
                capture.stdout,
                capture.stderr,
            )
        case ProcessStatus.COMPLETED:
            status = SandboxStatus.WORKER_FAILURE
            reason = CapabilityReason.WORKER_FAILURE
        case ProcessStatus.OUTPUT_LIMIT:
            status = SandboxStatus.OUTPUT_LIMIT
            reason = CapabilityReason.OUTPUT_LIMIT
        case ProcessStatus.TIMEOUT:
            status = SandboxStatus.TIMEOUT
            reason = CapabilityReason.TIMEOUT
        case unreachable:
            assert_never(unreachable)
    return SandboxOutcome(
        CapabilityMode.EMIT_ONLY,
        status,
        reason,
        capture.returncode,
        capture.stdout,
        capture.stderr,
    )


__all__ = (
    "BinaryMetadata",
    "CapabilityReason",
    "CapabilityStatus",
    "HostLayout",
    "ProbeCase",
    "ProbeParameters",
    "ProcessCapture",
    "ProcessStatus",
    "ResourcePolicy",
    "SandboxApproval",
    "SandboxOutcome",
    "SandboxRequest",
    "SandboxRequestError",
    "SandboxRuntime",
    "SandboxStatus",
    "TemplateId",
    "assess_capability",
    "build_bwrap_argv",
    "classify_bwrap_binary",
    "parse_request",
    "run_sandbox",
)
