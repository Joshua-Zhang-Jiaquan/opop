from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass

import pytest

from opop.gpu.contracts import CapabilityMode
from opop.gpu.runtime import sandbox
from opop.gpu.runtime._capability import CapabilityReason, ExecutionRoute, SandboxRuntime
from opop.gpu.runtime.environment_probe import (
    ProbeCommand,
    ProbeFailure,
    ProbeObservation,
    SubprocessProbeRunner,
    probe_environment,
)
from opop.gpu.runtime.sandbox import assess_capability


def test_baseline_non_wsl_host_is_emit_only_and_never_execute(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given a host that is not WSL (the native Windows situation this probe addresses).
    monkeypatch.setattr("opop.gpu.runtime._capability._is_wsl", lambda: False)

    # When the existing capability gate assesses the default emit-only runtime.
    status = assess_capability(SandboxRuntime.emit_only())

    # Then the current behavior is honestly EMIT_ONLY with HOST_NOT_WSL, never EXECUTE.
    assert status.mode is CapabilityMode.EMIT_ONLY
    assert status.reason is CapabilityReason.HOST_NOT_WSL
    assert status.mode is not CapabilityMode.EXECUTE


def test_baseline_sandbox_run_on_non_wsl_host_invokes_no_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given a non-WSL host and a forbidden process invocation seam.
    monkeypatch.setattr("opop.gpu.runtime._capability._is_wsl", lambda: False)

    def forbidden_invoke(argv: tuple[str, ...], policy: object) -> object:
        raise AssertionError(f"process invoked on non-WSL host: {argv!r}")

    monkeypatch.setattr(sandbox, "_invoke_bubblewrap", forbidden_invoke)
    request = sandbox.SandboxRequest(
        sandbox.TemplateId.BOUNDARY_PROBE,
        sandbox.ProbeParameters(sandbox.ProbeCase.GPU_SMOKE),
    )

    # When sandbox execution is requested.
    outcome = sandbox.run_sandbox(request, SandboxRuntime.emit_only())

    # Then the downgrade is typed and honest.
    assert outcome.mode is CapabilityMode.EMIT_ONLY
    assert outcome.status is sandbox.SandboxStatus.UNAVAILABLE
    assert outcome.reason is CapabilityReason.HOST_NOT_WSL


def _facts_payload(**overrides: object) -> str:
    facts: dict[str, object] = {
        "python_version": "3.12.4",
        "torch_version": "2.4.1+cu124",
        "cuda_available": True,
        "cuda_version": "12.4",
        "device_capability": [8, 9],
        "triton_version": "3.0.0",
        "triton_smoke_ok": True,
    }
    facts.update(overrides)
    return json.dumps(facts)


def _completed(stdout: str) -> ProbeObservation:
    return ProbeObservation(0, stdout, "", timed_out=False, pid=None, spawn_error=None)


@dataclass(frozen=True, slots=True)
class _FakeRunner:
    observations: dict[str, ProbeObservation]

    def run(self, command: ProbeCommand) -> ProbeObservation:
        return self.observations.get(
            command.label,
            ProbeObservation(None, "", "", timed_out=False, pid=None, spawn_error="not found"),
        )


def _native_ok(payload: str | None = None) -> ProbeObservation:
    return _completed(f"noise\n__OPOP_PROBE_FACTS__{payload or _facts_payload()}\n")


def _wsl_ok(payload: str | None = None) -> ProbeObservation:
    return _completed(f"__OPOP_PROBE_FACTS__{payload or _facts_payload(triton_smoke_ok=False)}\n")


def test_native_sm89_with_executable_triton_smoke_yields_native_windows_route() -> None:
    # Given a native SM89 toolchain whose Triton smoke kernel genuinely executed.
    runner = _FakeRunner({"native_smoke": _native_ok(), "wsl_facts": _wsl_ok()})

    # When the environment is probed on a Windows host.
    result = probe_environment(runner, platform_name="win32")

    # Then the route is native Windows Triton without any promotion or performance claim.
    assert result.route is ExecutionRoute.NATIVE_WINDOWS_TRITON
    assert result.failures == ()
    assert result.promotion_eligible is False
    assert result.performance_eligible is False


def test_wsl2_sm89_toolchain_yields_wsl_worker_route_when_native_absent() -> None:
    # Given no native CUDA but a WSL2 guest reporting an SM89 device and importable Triton.
    native = _native_ok(
        _facts_payload(
            cuda_available=False, device_capability=None, triton_version=None, triton_smoke_ok=False
        )
    )
    runner = _FakeRunner({"native_smoke": native, "wsl_facts": _wsl_ok()})

    # When the environment is probed.
    result = probe_environment(runner, platform_name="win32")

    # Then the honest pivot is the WSL2 worker route with the native gap recorded.
    assert result.route is ExecutionRoute.WSL2_WORKER
    assert ProbeFailure.CUDA_UNAVAILABLE in result.failures
    assert result.promotion_eligible is False


def test_neither_native_nor_wsl_yields_typed_local_unavailable() -> None:
    # Given a host with neither a native toolchain nor a reachable WSL2 guest.
    native = _native_ok(
        _facts_payload(
            torch_version=None,
            cuda_available=False,
            device_capability=None,
            triton_version=None,
            triton_smoke_ok=False,
        )
    )
    runner = _FakeRunner({"native_smoke": native})

    # When the environment is probed.
    result = probe_environment(runner, platform_name="win32")

    # Then the route is typed unavailable with concrete reasons from both probes.
    assert result.route is ExecutionRoute.LOCAL_EXECUTION_UNAVAILABLE
    assert ProbeFailure.TORCH_UNAVAILABLE in result.failures
    assert ProbeFailure.WSL_UNAVAILABLE in result.failures
    assert result.promotion_eligible is False
    assert result.performance_eligible is False


def test_hung_probe_is_bounded_and_reported_as_timeout() -> None:
    # Given a probe command that outlives its deadline.
    runner = _FakeRunner(
        {
            "native_smoke": ProbeObservation(
                None, "", "", timed_out=True, pid=42, spawn_error=None
            ),
        }
    )

    # When the environment is probed.
    result = probe_environment(runner, platform_name="win32")

    # Then the timeout is typed, never silently retried or promoted.
    assert result.route is ExecutionRoute.LOCAL_EXECUTION_UNAVAILABLE
    assert ProbeFailure.PROBE_TIMEOUT in result.failures


def test_malformed_probe_output_is_rejected_not_inferred() -> None:
    # Given a probe that exits zero but prints misleading non-JSON output.
    runner = _FakeRunner({"native_smoke": _completed("smoke ok, trust me\n")})

    # When the environment is probed.
    result = probe_environment(runner, platform_name="win32")

    # Then the unparseable success claim fails closed.
    assert result.route is ExecutionRoute.LOCAL_EXECUTION_UNAVAILABLE
    assert ProbeFailure.PROBE_MALFORMED_OUTPUT in result.failures


def test_cuda_device_with_wrong_architecture_is_not_native_despite_smoke_claim() -> None:
    # Given output claiming a successful smoke run on a non-SM89 (Turing) device.
    misleading = _native_ok(_facts_payload(device_capability=[7, 5], triton_smoke_ok=True))
    runner = _FakeRunner({"native_smoke": misleading})

    # When the environment is probed.
    result = probe_environment(runner, platform_name="win32")

    # Then the architecture fact overrides the success claim.
    assert result.route is ExecutionRoute.LOCAL_EXECUTION_UNAVAILABLE
    assert ProbeFailure.TARGET_SM_MISMATCH in result.failures


def test_environment_facts_are_deterministic_across_identical_probes() -> None:
    # Given two independent runners producing byte-identical observations.
    first = probe_environment(
        _FakeRunner({"native_smoke": _native_ok(), "wsl_facts": _completed("")}),
        platform_name="win32",
    )
    second = probe_environment(
        _FakeRunner({"native_smoke": _native_ok(), "wsl_facts": _completed("")}),
        platform_name="win32",
    )

    # When the environment manifests are rendered.
    # Then they are byte-identical, including the content identifier.
    assert first.facts.canonical_json() == second.facts.canonical_json()
    assert first.facts.content_id() == second.facts.content_id()
    assert json.loads(first.facts.canonical_json()) == json.loads(second.facts.canonical_json())


def test_stale_capability_snapshot_is_never_reused() -> None:
    # Given two supplied snapshots: first native-capable, then native-absent.
    capable = probe_environment(
        _FakeRunner({"native_smoke": _native_ok()}),
        platform_name="win32",
    )
    degraded = probe_environment(
        _FakeRunner({"native_smoke": _native_ok(_facts_payload(cuda_available=False))}),
        platform_name="win32",
    )

    # When each probe is evaluated independently.
    # Then the second result is recomputed, not inherited from the first.
    assert capable.route is ExecutionRoute.NATIVE_WINDOWS_TRITON
    assert degraded.route is ExecutionRoute.LOCAL_EXECUTION_UNAVAILABLE
    assert capable.facts.content_id() != degraded.facts.content_id()


@pytest.mark.parametrize(
    "runner",
    [
        _FakeRunner({"native_smoke": _native_ok(), "wsl_facts": _wsl_ok()}),
        _FakeRunner(
            {
                "native_smoke": _native_ok(_facts_payload(cuda_available=False)),
                "wsl_facts": _wsl_ok(),
            }
        ),
        _FakeRunner({}),
    ],
    ids=["native", "wsl2", "unavailable"],
)
def test_no_route_is_promotion_or_performance_eligible(runner: _FakeRunner) -> None:
    # Given any probe outcome, including a fully successful native one.
    result = probe_environment(runner, platform_name="win32")

    # When the result and its wire form are inspected.
    payload = json.loads(result.to_json())

    # Then exactly one typed route is present and it cannot promote or claim performance.
    assert result.route in tuple(ExecutionRoute)
    assert payload["route"] == result.route.value
    assert result.promotion_eligible is False
    assert result.performance_eligible is False
    assert payload["promotion_eligible"] is False
    assert payload["performance_eligible"] is False


def _pid_alive(pid: int) -> bool:
    if os.name == "nt":
        import ctypes

        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(0x1000, False, pid)
        if not handle:
            return False
        exit_code = ctypes.c_ulong(0)
        kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code))
        kernel32.CloseHandle(handle)
        return exit_code.value == 259
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def test_real_runner_kills_and_reaps_a_hung_probe_child() -> None:
    # Given a real child process that sleeps past its deadline.
    runner = SubprocessProbeRunner()
    command = ProbeCommand(
        argv=(sys.executable, "-c", "import time; time.sleep(30)"),
        timeout_seconds=0.5,
        label="native_smoke",
    )

    # When the runner enforces the deadline.
    observation = runner.run(command)

    # Then the timeout is explicit and the child is terminated and reaped.
    assert observation.timed_out is True
    assert observation.returncode is None
    assert observation.pid is not None
    assert _pid_alive(observation.pid) is False


def test_repeated_interruption_leaves_no_child_processes() -> None:
    # Given repeated mid-operation termination of hung probes.
    runner = SubprocessProbeRunner()
    command = ProbeCommand(
        argv=(sys.executable, "-c", "import time; time.sleep(30)"),
        timeout_seconds=0.3,
        label="native_smoke",
    )

    # When the probe is interrupted three times in a row.
    observations = [runner.run(command) for _ in range(3)]

    # Then every child is gone; nothing accumulates across interruptions.
    assert all(observation.timed_out for observation in observations)
    assert all(
        observation.pid is not None and not _pid_alive(observation.pid)
        for observation in observations
    )


def test_real_runner_is_noninteractive_and_does_not_inherit_stdin() -> None:
    # Given a probe child that would block forever reading an inherited terminal stdin.
    runner = SubprocessProbeRunner()
    command = ProbeCommand(
        argv=(sys.executable, "-c", "import sys; print(len(sys.stdin.read()))"),
        timeout_seconds=10.0,
        label="native_smoke",
    )

    # When the runner executes it.
    observation = runner.run(command)

    # Then stdin is detached (EOF immediately), so the probe completes noninteractively.
    assert observation.timed_out is False
    assert observation.returncode == 0
    assert observation.stdout.strip() == "0"


def test_spawn_failure_is_typed_not_raised() -> None:
    # Given a probe executable that does not exist.
    runner = SubprocessProbeRunner()
    command = ProbeCommand(
        argv=("opop-definitely-missing-executable", "--version"),
        timeout_seconds=5.0,
        label="wsl_facts",
    )

    # When the runner attempts to spawn it.
    observation = runner.run(command)

    # Then the failure is a typed observation, not an exception escaping the boundary.
    assert observation.spawn_error is not None
    assert observation.returncode is None


def test_json_status_agrees_with_exit_and_result_fields() -> None:
    # Given a probe result rendered for the CLI surface.
    result = probe_environment(_FakeRunner({}), platform_name="win32")
    payload = json.loads(result.to_json())

    # When the machine-readable fields are cross-checked.
    # Then route, failures, and eligibility flags are internally consistent.
    assert payload["route"] == ExecutionRoute.LOCAL_EXECUTION_UNAVAILABLE.value
    assert set(payload["failures"]) == {failure.value for failure in result.failures}
    assert (payload["route"] == ExecutionRoute.NATIVE_WINDOWS_TRITON.value) == (
        result.facts.native is not None
        and result.facts.native.triton_smoke_ok
        and result.facts.native.device_capability == (8, 9)
    )
