from __future__ import annotations

import io
import stat
import subprocess
from pathlib import Path

import pytest

from opop.gpu.contracts import CapabilityMode
from opop.gpu.runtime import sandbox
from opop.gpu.runtime.sandbox import (
    BinaryMetadata,
    CapabilityReason,
    CapabilityStatus,
    HostLayout,
    ProbeCase,
    ProbeParameters,
    ProcessCapture,
    ProcessStatus,
    ResourcePolicy,
    SandboxRequest,
    SandboxRuntime,
    SandboxStatus,
    TemplateId,
    build_bwrap_argv,
    run_sandbox,
)


def _request(case: ProbeCase = ProbeCase.GPU_SMOKE) -> SandboxRequest:
    return SandboxRequest(TemplateId.BOUNDARY_PROBE, ProbeParameters(case))


def test_bwrap_argv_exposes_only_read_only_inputs_toolchain_gpu_and_tmpfs_output() -> None:
    # Given the maintainer-owned host layout and one typed worker request.
    host = HostLayout.default()

    # When the Bubblewrap command is rendered.
    argv = build_bwrap_argv(_request(), host, ResourcePolicy.default())

    # Then namespaces, read-only binds, tmpfs output, and explicit GPU access are fixed.
    assert "--unshare-all" in argv
    assert "--share-net" not in argv
    assert ("--ro-bind", str(host.inputs), "/inputs") in tuple(zip(argv, argv[1:], argv[2:]))
    assert ("--ro-bind", str(host.toolchain), "/toolchain") in tuple(
        zip(argv, argv[1:], argv[2:])
    )
    assert ("--tmpfs", "/output") in tuple(zip(argv, argv[1:]))
    assert ("--dev-bind", str(host.gpu_device), "/dev/dxg") in tuple(
        zip(argv, argv[1:], argv[2:])
    )
    assert "--clearenv" in argv
    assert "--cap-drop" in argv
    assert "ALL" in argv


def test_bwrap_argv_has_no_repository_home_shadow_or_secret_environment_exposure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given a host environment containing a representative secret.
    monkeypatch.setenv("OPOP_TEST_SECRET", "must-not-cross-boundary")

    # When a request is rendered without accepting host paths or environment fields.
    argv = build_bwrap_argv(_request(ProbeCase.SECRET_ENVIRONMENT), HostLayout.default(), ResourcePolicy.default())
    rendered = "\0".join(argv)

    # Then no repository, home, sensitive host file, shell, or inherited secret is present.
    assert str(Path(__file__).resolve().parents[3]) not in rendered
    assert "/home" not in rendered
    assert "/etc" not in rendered
    assert "/etc/shadow" not in rendered
    assert "must-not-cross-boundary" not in rendered
    assert "sh -c" not in rendered


def test_setuid_binary_is_rejected_by_the_pure_security_gate() -> None:
    # Given metadata for an otherwise regular root-owned Bubblewrap executable.
    metadata = BinaryMetadata(
        mode=stat.S_IFREG | stat.S_IRUSR | stat.S_IXUSR | stat.S_ISUID,
        owner_uid=0,
        file_capabilities=False,
    )

    # When the non-setuid gate classifies it.
    reason = sandbox.classify_bwrap_binary(metadata)

    # Then execution is forbidden specifically because privilege elevation is present.
    assert reason is CapabilityReason.BWRAP_PRIVILEGED


def test_missing_capability_never_invokes_a_process(monkeypatch: pytest.MonkeyPatch) -> None:
    # Given an explicit unavailable capability result.
    unavailable = CapabilityStatus.emit_only(CapabilityReason.CAPABILITY_MISSING)
    monkeypatch.setattr(sandbox, "assess_capability", lambda runtime: unavailable)

    def forbidden_invoke(argv: tuple[str, ...], policy: ResourcePolicy) -> ProcessCapture:
        raise AssertionError(f"process invoked without capability: {argv!r}, {policy!r}")

    monkeypatch.setattr(sandbox, "_invoke_bubblewrap", forbidden_invoke)

    # When sandbox execution is requested.
    outcome = run_sandbox(_request(), SandboxRuntime.emit_only())

    # Then the only result is machine-readable emit-only, with no subprocess fallback.
    assert outcome.mode is CapabilityMode.EMIT_ONLY
    assert outcome.status is SandboxStatus.UNAVAILABLE
    assert outcome.reason is CapabilityReason.CAPABILITY_MISSING


@pytest.mark.parametrize(
    ("process_status", "sandbox_status", "reason"),
    [
        (ProcessStatus.OUTPUT_LIMIT, SandboxStatus.OUTPUT_LIMIT, CapabilityReason.OUTPUT_LIMIT),
        (ProcessStatus.TIMEOUT, SandboxStatus.TIMEOUT, CapabilityReason.TIMEOUT),
    ],
)
def test_watchdog_failure_can_only_downgrade_to_emit_only(
    process_status: ProcessStatus,
    sandbox_status: SandboxStatus,
    reason: CapabilityReason,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given a capability that passed and a host watchdog reporting adversarial abuse.
    available = CapabilityStatus.execute("bubblewrap 0.11.2")
    monkeypatch.setattr(sandbox, "assess_capability", lambda runtime: available)
    monkeypatch.setattr(
        sandbox,
        "_invoke_bubblewrap",
        lambda argv, policy: ProcessCapture(process_status, None, b"", b""),
    )

    # When the execution result crosses the fail-closed boundary.
    outcome = run_sandbox(_request(), SandboxRuntime.emit_only())

    # Then timeout and oversized output are never reported as execution success.
    assert outcome.mode is CapabilityMode.EMIT_ONLY
    assert outcome.status is sandbox_status
    assert outcome.reason is reason


class _FakeProcess:
    def __init__(self, stdout: bytes, *, times_out: bool = False) -> None:
        self.stdout = io.BytesIO(stdout)
        self.stderr = io.BytesIO()
        self.pid = 1234
        self.returncode: int | None = None
        self._times_out = times_out
        self.killed = False

    def wait(self, timeout: float | None = None) -> int:
        if self._times_out and not self.killed:
            assert timeout is not None
            raise subprocess.TimeoutExpired("bwrap", timeout)
        self.returncode = 137 if self.killed else 0
        return self.returncode

    def kill(self) -> None:
        self.killed = True


def test_process_invocation_closes_descriptors_clears_environment_and_bounds_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given a process that emits beyond the host output allowance.
    process = _FakeProcess(b"x" * 1_024)
    observed: dict[str, bool | dict[str, str]] = {}

    def fake_popen(argv: tuple[str, ...], **kwargs: bool | dict[str, str]) -> _FakeProcess:
        observed.update(kwargs)
        return process

    monkeypatch.setattr(sandbox._watchdog.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(sandbox._watchdog, "_kill_process_group", lambda child: child.kill())

    # When the real host-side collector supervises it.
    capture = sandbox._invoke_bubblewrap(
        ("/usr/bin/bwrap", "--version"),
        ResourcePolicy(timeout_seconds=1.0, max_output_bytes=64),
    )

    # Then the process is killed, output is bounded, descriptors close, and env is empty.
    assert capture.status is ProcessStatus.OUTPUT_LIMIT
    assert len(capture.stdout) <= 64
    assert process.killed is True
    assert observed["close_fds"] is True
    assert observed["start_new_session"] is True
    assert observed["env"] == {}


def test_process_invocation_enforces_the_host_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    # Given a process that outlives the host watchdog.
    process = _FakeProcess(b"", times_out=True)
    monkeypatch.setattr(sandbox._watchdog.subprocess, "Popen", lambda argv, **kwargs: process)
    monkeypatch.setattr(sandbox._watchdog, "_kill_process_group", lambda child: child.kill())

    # When the real host-side collector supervises it.
    capture = sandbox._invoke_bubblewrap(
        ("/usr/bin/bwrap", "--version"),
        ResourcePolicy(timeout_seconds=0.01, max_output_bytes=64),
    )

    # Then the entire process group is killed and timeout is explicit.
    assert capture.status is ProcessStatus.TIMEOUT
    assert process.killed is True
