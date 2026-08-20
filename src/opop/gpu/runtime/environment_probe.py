"""Honest native-Windows / WSL2 SM89 execution capability probe.

Answers exactly one question with typed evidence: can THIS host execute SM89
Triton kernels natively on Windows, can it pivot to a WSL2 worker, or is local
execution unavailable? The probe records environment and isolation facts only.
It never installs software, mutates the environment, starts a persistent
process, or claims performance or promotion eligibility: a CUDA device alone is
insufficient, and the native route additionally requires an executable Triton
smoke kernel that genuinely ran. When a real smoke launch is unsafe or
unavailable, the typed result is unavailable rather than inferred success.

Probe commands are injectable (``ProbeRunner`` protocol), bounded by timeout,
noninteractive (stdin detached), and every spawned child is killed and reaped
before the runner returns. The production runner passes a minimal allowlisted
environment (no secrets, no PYTHONPATH) to children.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from dataclasses import dataclass
from enum import StrEnum, unique
from typing import Final, Literal, Protocol, assert_never

from ._capability import ExecutionRoute
from ._probe_child import CHILD_SCRIPT, ToolchainFacts, parse_toolchain_facts

TARGET_CAPABILITY: Final = (8, 9)
_NATIVE_TIMEOUT_SECONDS: Final = 120.0
_WSL_TIMEOUT_SECONDS: Final = 120.0
_CHILD_ENV_KEYS: Final = ("SystemRoot", "WINDIR", "ComSpec", "PATH", "TEMP", "TMP")


@unique
class ProbeFailure(StrEnum):
    PLATFORM_NOT_WINDOWS = "platform_not_windows"
    PROBE_TIMEOUT = "probe_timeout"
    PROBE_SPAWN_FAILED = "probe_spawn_failed"
    PROBE_COMMAND_FAILED = "probe_command_failed"
    PROBE_MALFORMED_OUTPUT = "probe_malformed_output"
    TORCH_UNAVAILABLE = "torch_unavailable"
    CUDA_UNAVAILABLE = "cuda_unavailable"
    TARGET_SM_MISMATCH = "target_sm_mismatch"
    TRITON_UNAVAILABLE = "triton_unavailable"
    TRITON_SMOKE_FAILED = "triton_smoke_failed"
    WSL_UNAVAILABLE = "wsl_unavailable"
    WSL_CUDA_UNAVAILABLE = "wsl_cuda_unavailable"
    WSL_TARGET_SM_MISMATCH = "wsl_target_sm_mismatch"
    WSL_TRITON_UNAVAILABLE = "wsl_triton_unavailable"


@dataclass(frozen=True, slots=True)
class ProbeCommand:
    argv: tuple[str, ...]
    timeout_seconds: float
    label: str


@dataclass(frozen=True, slots=True)
class ProbeObservation:
    returncode: int | None
    stdout: str
    stderr: str
    timed_out: bool
    pid: int | None
    spawn_error: str | None


class ProbeRunner(Protocol):
    def run(self, command: ProbeCommand) -> ProbeObservation: ...


@dataclass(frozen=True, slots=True)
class EnvironmentFacts:
    platform: str
    host_python_version: str
    native: ToolchainFacts | None
    wsl: ToolchainFacts | None

    def canonical_json(self) -> str:
        return json.dumps(_facts_mapping(self), sort_keys=True, separators=(",", ":"))

    def content_id(self) -> str:
        digest = hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()
        return f"sha256:{digest}"


@dataclass(frozen=True, slots=True)
class EnvironmentProbeResult:
    route: ExecutionRoute
    failures: tuple[ProbeFailure, ...]
    facts: EnvironmentFacts
    child_pids: tuple[int, ...]
    promotion_eligible: Literal[False] = False
    performance_eligible: Literal[False] = False

    def to_json(self) -> str:
        payload = {
            "route": self.route.value,
            "failures": [failure.value for failure in self.failures],
            "isolation": _isolation_fact(self.route),
            "facts": _facts_mapping(self.facts),
            "facts_content_id": self.facts.content_id(),
            "child_pids": list(self.child_pids),
            "children_reaped": True,
            "temp_files_created": 0,
            "promotion_eligible": self.promotion_eligible,
            "performance_eligible": self.performance_eligible,
        }
        return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def _isolation_fact(route: ExecutionRoute) -> str:
    match route:
        case ExecutionRoute.NATIVE_WINDOWS_TRITON:
            return "native_windows_process_no_sandbox"
        case ExecutionRoute.WSL2_WORKER:
            return "wsl2_vm_boundary_sandbox_assessment_separate"
        case ExecutionRoute.LOCAL_EXECUTION_UNAVAILABLE:
            return "none"
        case unreachable:
            assert_never(unreachable)


def _toolchain_mapping(facts: ToolchainFacts) -> dict[str, object]:
    return {
        "python_version": facts.python_version,
        "torch_version": facts.torch_version,
        "cuda_available": facts.cuda_available,
        "cuda_version": facts.cuda_version,
        "device_capability": (
            list(facts.device_capability) if facts.device_capability is not None else None
        ),
        "triton_version": facts.triton_version,
        "triton_smoke_ok": facts.triton_smoke_ok,
    }


def _facts_mapping(facts: EnvironmentFacts) -> dict[str, object]:
    return {
        "platform": facts.platform,
        "host_python_version": facts.host_python_version,
        "native": _toolchain_mapping(facts.native) if facts.native is not None else None,
        "wsl": _toolchain_mapping(facts.wsl) if facts.wsl is not None else None,
    }


def _child_env() -> dict[str, str]:
    return {key: os.environ[key] for key in _CHILD_ENV_KEYS if key in os.environ}


class SubprocessProbeRunner:
    """Bounded, noninteractive probe runner; kills and reaps children on timeout."""

    def run(self, command: ProbeCommand) -> ProbeObservation:
        try:
            process = subprocess.Popen(
                command.argv,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=_child_env(),
                shell=False,
            )
        except OSError as error:
            return ProbeObservation(None, "", "", False, None, str(error))
        try:
            stdout, stderr = process.communicate(timeout=command.timeout_seconds)
            return ProbeObservation(process.returncode, stdout, stderr, False, process.pid, None)
        except subprocess.TimeoutExpired:
            process.kill()
            stdout, stderr = process.communicate()
            return ProbeObservation(None, stdout, stderr, True, process.pid, None)


def _native_gate(facts: ToolchainFacts) -> tuple[ProbeFailure, ...]:
    failures: list[ProbeFailure] = []
    if facts.torch_version is None:
        failures.append(ProbeFailure.TORCH_UNAVAILABLE)
    if facts.torch_version is not None and not facts.cuda_available:
        failures.append(ProbeFailure.CUDA_UNAVAILABLE)
    if facts.cuda_available and facts.device_capability != TARGET_CAPABILITY:
        failures.append(ProbeFailure.TARGET_SM_MISMATCH)
    if facts.cuda_available and facts.device_capability == TARGET_CAPABILITY:
        if facts.triton_version is None:
            failures.append(ProbeFailure.TRITON_UNAVAILABLE)
        elif not facts.triton_smoke_ok:
            failures.append(ProbeFailure.TRITON_SMOKE_FAILED)
    return tuple(failures)


def _wsl_gate(facts: ToolchainFacts) -> tuple[ProbeFailure, ...]:
    failures: list[ProbeFailure] = []
    if not facts.cuda_available:
        failures.append(ProbeFailure.WSL_CUDA_UNAVAILABLE)
    elif facts.device_capability != TARGET_CAPABILITY:
        failures.append(ProbeFailure.WSL_TARGET_SM_MISMATCH)
    if facts.cuda_available and facts.device_capability == TARGET_CAPABILITY:
        if facts.triton_version is None:
            failures.append(ProbeFailure.WSL_TRITON_UNAVAILABLE)
    return tuple(failures)


def _observation_failures(observation: ProbeObservation, *, wsl: bool) -> tuple[ProbeFailure, ...]:
    if observation.spawn_error is not None:
        return (ProbeFailure.WSL_UNAVAILABLE,) if wsl else (ProbeFailure.PROBE_SPAWN_FAILED,)
    if observation.timed_out:
        return (ProbeFailure.WSL_UNAVAILABLE,) if wsl else (ProbeFailure.PROBE_TIMEOUT,)
    if observation.returncode != 0:
        return (ProbeFailure.WSL_UNAVAILABLE,) if wsl else (ProbeFailure.PROBE_COMMAND_FAILED,)
    return (ProbeFailure.WSL_UNAVAILABLE,) if wsl else (ProbeFailure.PROBE_MALFORMED_OUTPUT,)


def probe_environment(
    runner: ProbeRunner,
    *,
    platform_name: str | None = None,
) -> EnvironmentProbeResult:
    """Probe native Windows and WSL2 SM89 execution capability once, honestly."""
    host_platform = sys.platform if platform_name is None else platform_name
    failures: list[ProbeFailure] = []
    pids: list[int] = []

    native_facts: ToolchainFacts | None = None
    native_ok = False
    if host_platform != "win32":
        failures.append(ProbeFailure.PLATFORM_NOT_WINDOWS)
    else:
        native = runner.run(
            ProbeCommand(
                (sys.executable, "-c", CHILD_SCRIPT, "smoke"),
                _NATIVE_TIMEOUT_SECONDS,
                "native_smoke",
            )
        )
        if native.pid is not None:
            pids.append(native.pid)
        if native.spawn_error is None and not native.timed_out and native.returncode == 0:
            native_facts = parse_toolchain_facts(native.stdout)
        if native_facts is None:
            failures.extend(_observation_failures(native, wsl=False))
        else:
            gate = _native_gate(native_facts)
            failures.extend(gate)
            native_ok = not gate

    wsl = runner.run(
        ProbeCommand(
            ("wsl.exe", "--", "python3", "-c", CHILD_SCRIPT),
            _WSL_TIMEOUT_SECONDS,
            "wsl_facts",
        )
    )
    if wsl.pid is not None:
        pids.append(wsl.pid)
    wsl_facts: ToolchainFacts | None = None
    wsl_ok = False
    if wsl.spawn_error is None and not wsl.timed_out and wsl.returncode == 0:
        wsl_facts = parse_toolchain_facts(wsl.stdout)
    if wsl_facts is None:
        failures.extend(_observation_failures(wsl, wsl=True))
    else:
        wsl_gate = _wsl_gate(wsl_facts)
        failures.extend(wsl_gate)
        wsl_ok = not wsl_gate

    if native_ok:
        route = ExecutionRoute.NATIVE_WINDOWS_TRITON
    elif wsl_ok:
        route = ExecutionRoute.WSL2_WORKER
    else:
        route = ExecutionRoute.LOCAL_EXECUTION_UNAVAILABLE

    facts = EnvironmentFacts(host_platform, platform.python_version(), native_facts, wsl_facts)
    return EnvironmentProbeResult(route, tuple(failures), facts, tuple(pids))


def main() -> int:
    result = probe_environment(SubprocessProbeRunner())
    sys.stdout.write(result.to_json() + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
