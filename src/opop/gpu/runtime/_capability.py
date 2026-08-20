from __future__ import annotations

import hashlib
import os
import platform
import stat
import subprocess
from dataclasses import dataclass
from enum import StrEnum, unique
from pathlib import Path
from typing import Final

from opop.gpu.contracts import CapabilityMode

from ._watchdog import ResourcePolicy

_EXPECTED_BWRAP_VERSION: Final = "bubblewrap 0.11.2"
_HEX_DIGEST_LENGTH: Final = 64


@unique
class CapabilityReason(StrEnum):
    HOST_NOT_WSL = "host_not_wsl"
    BWRAP_MISSING = "bwrap_missing"
    BWRAP_NOT_REGULAR = "bwrap_not_regular"
    BWRAP_PRIVILEGED = "bwrap_setuid_setgid_or_file_capability"
    BWRAP_UNTRUSTED_OWNER = "bwrap_not_root_owned"
    BWRAP_WRITABLE = "bwrap_group_or_world_writable"
    BWRAP_INSPECTION_FAILED = "bwrap_inspection_failed"
    CAPABILITY_MISSING = "reviewed_capability_missing"
    BWRAP_DIGEST_MISMATCH = "bwrap_digest_mismatch"
    BWRAP_VERSION_MISMATCH = "bwrap_version_mismatch"
    USER_NAMESPACE_UNAVAILABLE = "unprivileged_user_namespace_unavailable"
    PRLIMIT_UNAVAILABLE = "prlimit_unavailable"
    WORKER_UNAVAILABLE = "audited_worker_unavailable"
    WORKER_DIGEST_MISMATCH = "audited_worker_digest_mismatch"
    INPUTS_UNAVAILABLE = "read_only_inputs_unavailable"
    TOOLCHAIN_UNAVAILABLE = "read_only_toolchain_unavailable"
    GPU_DEVICE_UNAVAILABLE = "wsl_gpu_device_unavailable"
    GPU_LIBRARIES_UNAVAILABLE = "wsl_gpu_libraries_unavailable"
    OUTPUT_LIMIT = "host_output_limit_exceeded"
    TIMEOUT = "host_watchdog_timeout"
    WORKER_FAILURE = "sandbox_worker_failed"


@unique
class ExecutionRoute(StrEnum):
    NATIVE_WINDOWS_TRITON = "native_windows_triton"
    WSL2_WORKER = "wsl2_worker"
    LOCAL_EXECUTION_UNAVAILABLE = "local_execution_unavailable"


@dataclass(frozen=True, slots=True)
class SandboxConfigurationError(Exception):
    detail: str

    def __str__(self) -> str:
        return f"invalid sandbox configuration: {self.detail}"


@dataclass(frozen=True, slots=True)
class HostLayout:
    bwrap: Path
    prlimit: Path
    worker: Path
    inputs: Path
    toolchain: Path
    gpu_device: Path
    gpu_libraries: Path
    userns_toggle: Path
    userns_limit: Path

    def __post_init__(self) -> None:
        if not all(path.as_posix().startswith("/") for path in self.paths):
            raise SandboxConfigurationError("host layout paths must be absolute POSIX paths")

    @property
    def paths(self) -> tuple[Path, ...]:
        return (
            self.bwrap,
            self.prlimit,
            self.worker,
            self.inputs,
            self.toolchain,
            self.gpu_device,
            self.gpu_libraries,
            self.userns_toggle,
            self.userns_limit,
        )

    @classmethod
    def default(cls) -> HostLayout:
        return cls(
            bwrap=Path("/usr/bin/bwrap"),
            prlimit=Path("/usr/bin/prlimit"),
            worker=Path("/opt/opop/gpu/bin/opop-gpu-worker"),
            inputs=Path("/opt/opop/gpu/inputs"),
            toolchain=Path("/opt/opop/gpu/toolchain"),
            gpu_device=Path("/dev/dxg"),
            gpu_libraries=Path("/usr/lib/wsl/lib"),
            userns_toggle=Path("/proc/sys/kernel/unprivileged_userns_clone"),
            userns_limit=Path("/proc/sys/user/max_user_namespaces"),
        )


@dataclass(frozen=True, slots=True)
class SandboxApproval:
    bwrap_sha256: str
    worker_sha256: str

    def __post_init__(self) -> None:
        for digest in (self.bwrap_sha256, self.worker_sha256):
            if len(digest) != _HEX_DIGEST_LENGTH or any(
                character not in "0123456789abcdef" for character in digest
            ):
                raise SandboxConfigurationError("approved digests must be lowercase SHA-256")


@dataclass(frozen=True, slots=True)
class SandboxRuntime:
    host: HostLayout
    policy: ResourcePolicy
    approval: SandboxApproval | None

    @classmethod
    def emit_only(cls) -> SandboxRuntime:
        return cls(HostLayout.default(), ResourcePolicy.default(), None)


@dataclass(frozen=True, slots=True)
class BinaryMetadata:
    mode: int
    owner_uid: int
    file_capabilities: bool


@dataclass(frozen=True, slots=True)
class CapabilityStatus:
    mode: CapabilityMode
    reason: CapabilityReason | None
    bwrap_version: str | None
    non_setuid: bool

    @classmethod
    def emit_only(cls, reason: CapabilityReason) -> CapabilityStatus:
        return cls(CapabilityMode.EMIT_ONLY, reason, None, False)

    @classmethod
    def execute(cls, version: str) -> CapabilityStatus:
        return cls(CapabilityMode.EXECUTE, None, version, True)


def classify_bwrap_binary(metadata: BinaryMetadata) -> CapabilityReason | None:
    if not stat.S_ISREG(metadata.mode):
        return CapabilityReason.BWRAP_NOT_REGULAR
    if metadata.mode & (stat.S_ISUID | stat.S_ISGID) or metadata.file_capabilities:
        return CapabilityReason.BWRAP_PRIVILEGED
    if metadata.owner_uid != 0:
        return CapabilityReason.BWRAP_UNTRUSTED_OWNER
    if metadata.mode & (stat.S_IWGRP | stat.S_IWOTH):
        return CapabilityReason.BWRAP_WRITABLE
    return None


def _binary_metadata(path: Path) -> BinaryMetadata:
    from ._posix import has_file_capabilities

    details = path.stat()
    return BinaryMetadata(details.st_mode, details.st_uid, has_file_capabilities(path))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as artifact:
        while chunk := artifact.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _read_bwrap_version(path: Path) -> str | None:
    try:
        result = subprocess.run(
            [str(path), "--version"],
            check=False,
            capture_output=True,
            text=True,
            close_fds=True,
            env={},
            timeout=2,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def _is_wsl() -> bool:
    return os.name == "posix" and "microsoft" in platform.release().casefold()


def _secure_artifact(path: Path, *, directory: bool = False) -> bool:
    try:
        details = path.stat()
    except OSError:
        return False
    expected_kind = stat.S_ISDIR(details.st_mode) if directory else stat.S_ISREG(details.st_mode)
    return expected_kind and details.st_uid == 0 and not details.st_mode & (stat.S_IWGRP | stat.S_IWOTH)


def _user_namespaces_available(host: HostLayout) -> bool:
    try:
        enabled = host.userns_toggle.read_text(encoding="ascii").strip() == "1"
        namespace_limit = int(host.userns_limit.read_text(encoding="ascii").strip())
    except (OSError, UnicodeError, ValueError):
        return False
    return enabled and namespace_limit > 0


def assess_capability(runtime: SandboxRuntime) -> CapabilityStatus:
    host = runtime.host
    if not _is_wsl():
        return CapabilityStatus.emit_only(CapabilityReason.HOST_NOT_WSL)
    try:
        metadata = _binary_metadata(host.bwrap)
    except FileNotFoundError:
        return CapabilityStatus.emit_only(CapabilityReason.BWRAP_MISSING)
    except OSError:
        return CapabilityStatus.emit_only(CapabilityReason.BWRAP_INSPECTION_FAILED)
    binary_reason = classify_bwrap_binary(metadata)
    if binary_reason is not None:
        return CapabilityStatus.emit_only(binary_reason)
    approval = runtime.approval
    if approval is None:
        return CapabilityStatus.emit_only(CapabilityReason.CAPABILITY_MISSING)
    if _sha256(host.bwrap) != approval.bwrap_sha256:
        return CapabilityStatus.emit_only(CapabilityReason.BWRAP_DIGEST_MISMATCH)
    version = _read_bwrap_version(host.bwrap)
    if version != _EXPECTED_BWRAP_VERSION:
        return CapabilityStatus.emit_only(CapabilityReason.BWRAP_VERSION_MISMATCH)
    checks = (
        (_user_namespaces_available(host), CapabilityReason.USER_NAMESPACE_UNAVAILABLE),
        (_secure_artifact(host.prlimit), CapabilityReason.PRLIMIT_UNAVAILABLE),
        (
            _secure_artifact(host.worker) and os.access(host.worker, os.X_OK),
            CapabilityReason.WORKER_UNAVAILABLE,
        ),
    )
    for available, reason in checks:
        if not available:
            return CapabilityStatus.emit_only(reason)
    if _sha256(host.worker) != approval.worker_sha256:
        return CapabilityStatus.emit_only(CapabilityReason.WORKER_DIGEST_MISMATCH)
    if not host.inputs.is_dir():
        return CapabilityStatus.emit_only(CapabilityReason.INPUTS_UNAVAILABLE)
    if not _secure_artifact(host.toolchain, directory=True):
        return CapabilityStatus.emit_only(CapabilityReason.TOOLCHAIN_UNAVAILABLE)
    try:
        gpu_mode = host.gpu_device.stat().st_mode
    except OSError:
        return CapabilityStatus.emit_only(CapabilityReason.GPU_DEVICE_UNAVAILABLE)
    if not stat.S_ISCHR(gpu_mode):
        return CapabilityStatus.emit_only(CapabilityReason.GPU_DEVICE_UNAVAILABLE)
    if not _secure_artifact(host.gpu_libraries, directory=True):
        return CapabilityStatus.emit_only(CapabilityReason.GPU_LIBRARIES_UNAVAILABLE)
    return CapabilityStatus.execute(version)
