from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from opop.gpu.runtime import _capability

_ZERO_CAPABILITIES: Final = "0000000000000000"
APPROVED_BWRAP_SHA256: Final = "69abc30005d2186baf7737feacd8da35633b93cf5af38838ecff17c5f8e924f6"
_REQUIRED_NAMESPACES: Final = frozenset({"user", "mnt", "net", "ipc", "uts"})
_READ_ONLY_MOUNTS: Final = frozenset({"/usr", "/app", "/input.pt", "/config.json", "/tokenizer.json"})
_WRITABLE_MOUNTS: Final = frozenset({"/output", "/tmp"})
_FORBIDDEN_MOUNT_TERMS: Final = (
    ("/dev/dxg", "gpu device"),
    ("/home", "credential bind"),
    (".ssh", "credential bind"),
    ("/source", "source bind"),
    ("/compiler", "compiler bind"),
    ("/gcc", "compiler bind"),
)


@dataclass(frozen=True, slots=True)
class SandboxProfileError(Exception):
    detail: str

    def __str__(self) -> str:
        return f"CPU Bubblewrap profile rejected: {self.detail}"


@dataclass(frozen=True, slots=True)
class ProfileSnapshot:
    namespaces: tuple[str, str]
    status: str
    uid_map: str
    gid_map: str
    mountinfo: str
    route: str


@dataclass(frozen=True, slots=True)
class _Mount:
    point: str
    options: frozenset[str]


def _digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _canonical_profile(worker_digest: str, host_uid: int, host_gid: int) -> bytes:
    return json.dumps(
        {"host_gid": host_gid, "host_uid": host_uid, "mounts": sorted(_READ_ONLY_MOUNTS), "worker": worker_digest},
        separators=(",", ":"),
        sort_keys=True,
    ).encode("ascii")


def profile_digest(worker_digest: str, *, host_uid: int, host_gid: int) -> str:
    return _digest(_canonical_profile(worker_digest, host_uid, host_gid))


def validate_approved_bwrap(path: Path) -> Path:
    try:
        actual_digest = _capability._sha256(path)
    except OSError as error:
        raise SandboxProfileError("Bubblewrap inspection failed") from error
    if actual_digest != APPROVED_BWRAP_SHA256:
        raise SandboxProfileError("Bubblewrap digest mismatch")
    try:
        metadata = _capability._binary_metadata(path)
    except (OSError, TypeError) as error:
        raise SandboxProfileError("Bubblewrap inspection failed") from error
    reason = _capability.classify_bwrap_binary(metadata)
    if reason is not None:
        raise SandboxProfileError(f"Bubblewrap rejected: {reason.value}")
    if _capability._read_bwrap_version(path) != _capability._EXPECTED_BWRAP_VERSION:
        raise SandboxProfileError("Bubblewrap version mismatch")
    return path


def read_profile_snapshot(preserved_host_namespaces: str) -> ProfileSnapshot:
    try:
        worker = "\n".join(
            f"{name}:{os.readlink(f'/proc/self/ns/{name}')}" for name in sorted(_REQUIRED_NAMESPACES)
        )
        return ProfileSnapshot(
            (worker, preserved_host_namespaces),
            Path("/proc/self/status").read_text(encoding="ascii"),
            Path("/proc/self/uid_map").read_text(encoding="ascii"),
            Path("/proc/self/gid_map").read_text(encoding="ascii"),
            Path("/proc/self/mountinfo").read_text(encoding="ascii"),
            Path("/proc/net/route").read_text(encoding="ascii"),
        )
    except OSError as error:
        raise SandboxProfileError("kernel profile records unavailable") from error


def _records(value: str, label: str) -> dict[str, str]:
    records = dict(line.split(":", 1) for line in value.splitlines() if ":" in line)
    if set(records) != _REQUIRED_NAMESPACES:
        raise SandboxProfileError(f"{label} namespaces are incomplete")
    return records


def _parse_mounts(value: str) -> tuple[_Mount, ...]:
    mounts: list[_Mount] = []
    for line in value.splitlines():
        left, separator, _ = line.partition(" - ")
        fields = left.split()
        if not separator or len(fields) < 6:
            raise SandboxProfileError("mountinfo is malformed")
        mounts.append(_Mount(fields[4], frozenset(fields[5].split(","))))
    return tuple(mounts)


def _status(value: str) -> dict[str, str]:
    return {key: item.strip() for line in value.splitlines() if ":" in line for key, item in (line.split(":", 1),)}


def _exact_map(value: str, expected_id: int, label: str) -> None:
    if value.split() != ["0", str(expected_id), "1"]:
        raise SandboxProfileError(f"{label} map is not exact")


def _check_namespaces(snapshot: ProfileSnapshot) -> None:
    worker, host = (_records(value, label) for value, label in zip(snapshot.namespaces, ("worker", "host"), strict=True))
    if any(worker[name] == host[name] for name in _REQUIRED_NAMESPACES):
        raise SandboxProfileError("namespaces are shared with the host")


def _check_status(snapshot: ProfileSnapshot) -> None:
    status = _status(snapshot.status)
    if status.get("Uid") != "0\t0\t0\t0" or status.get("Gid") != "0\t0\t0\t0":
        raise SandboxProfileError("worker uid or gid is not root inside the user namespace")
    for capability, label in (
        ("CapEff", "effective"),
        ("CapPrm", "permitted"),
        ("CapBnd", "bounding"),
        ("CapAmb", "ambient"),
    ):
        if status.get(capability) != _ZERO_CAPABILITIES:
            raise SandboxProfileError(f"{label} capability is nonzero")
    if status.get("NoNewPrivs") != "1":
        raise SandboxProfileError("no new privileges is disabled")


def _check_mounts(snapshot: ProfileSnapshot) -> None:
    mounts = _parse_mounts(snapshot.mountinfo)
    points = {mount.point: mount for mount in mounts}
    if not _READ_ONLY_MOUNTS <= points.keys():
        raise SandboxProfileError("read only input mounts are incomplete")
    if any("rw" in points[path].options for path in _READ_ONLY_MOUNTS):
        raise SandboxProfileError("read only input mount is writable")
    if not _WRITABLE_MOUNTS <= points.keys() or any("rw" not in points[path].options for path in _WRITABLE_MOUNTS):
        raise SandboxProfileError("output or tmp mount is not writable")
    for mount in mounts:
        for term, label in _FORBIDDEN_MOUNT_TERMS:
            if term in mount.point:
                raise SandboxProfileError(f"{label} is present")
        if mount.point not in _WRITABLE_MOUNTS and "rw" in mount.options and mount.point not in {"/dev", "/proc"}:
            raise SandboxProfileError("writable host bind is present")


def _check_route(route: str) -> None:
    if len([line for line in route.splitlines() if line.strip()]) != 1:
        raise SandboxProfileError("network route is present")


def attest_worker_profile(
    snapshot: ProfileSnapshot,
    bound_profile_digest: str,
    worker_digest: str,
    *,
    host_uid: int,
    host_gid: int,
) -> None:
    if bound_profile_digest != profile_digest(worker_digest, host_uid=host_uid, host_gid=host_gid):
        raise SandboxProfileError("profile digest does not bind this worker")
    _check_namespaces(snapshot)
    _exact_map(snapshot.uid_map, host_uid, "uid")
    _exact_map(snapshot.gid_map, host_gid, "gid")
    _check_status(snapshot)
    _check_mounts(snapshot)
    _check_route(snapshot.route)
