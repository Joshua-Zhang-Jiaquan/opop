from __future__ import annotations

import hashlib
import hmac
import os
import secrets
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Protocol

from .sdpa_authorization import (
    CampaignToken,
    ExternalEvaluatorPermission,
    ExternalEvaluatorPermissionRequest,
    _campaign_identity,
    _canonical,
    _normalized_path,
    verify_external_evaluator_authorization,
)
from .sdpa_freeze import FinalProtocolError, FreezeProof

_CAPABILITY_KEY: Final = secrets.token_bytes(32)


@dataclass(frozen=True, slots=True)
class SinkReceipt:
    sha256: str
    status: str


@dataclass(frozen=True, slots=True)
class AtomicResultSink:
    output_path: Path
    _nonce: str = ""
    _mac: str = ""


@dataclass(frozen=True, slots=True)
class SinkReceiptHandle:
    _nonce: str = ""


@dataclass(frozen=True, slots=True)
class FinalEvaluatorLaunch:
    sink: AtomicResultSink
    receipt: SinkReceiptHandle


@dataclass(frozen=True, slots=True)
class FinalEvaluatorLaunchRequest:
    permission: ExternalEvaluatorPermission
    token: CampaignToken
    proof: FreezeProof
    destination: Path


class SinkEvaluationContext(Protocol):
    @property
    def sink(self) -> AtomicResultSink: ...

    @property
    def permission(self) -> ExternalEvaluatorPermission: ...

    @property
    def token(self) -> CampaignToken: ...

    @property
    def proof(self) -> FreezeProof: ...


@dataclass(slots=True)
class _SinkGrant:
    permission: ExternalEvaluatorPermission
    campaign_identity: str
    freeze_digest: str
    destination: Path
    mac: str
    sink: AtomicResultSink
    receipt_handle: SinkReceiptHandle
    directory_fd: int | None
    consumed: bool = False
    receipt: SinkReceipt | None = None


_SINK_GRANTS: dict[str, _SinkGrant] = {}


def _capability_payload(permission: ExternalEvaluatorPermission, campaign_identity: str, proof: FreezeProof, destination: Path, nonce: str) -> bytes:
    descriptor = permission.authorization_descriptor
    if descriptor is None:
        raise FinalProtocolError("validated evaluator permission is required to launch final evaluation")
    return _canonical({"authorization": hashlib.sha256(descriptor).hexdigest(), "campaign": campaign_identity, "destination": str(destination), "freeze": proof.digest, "nonce": nonce, "state": "verified"})


def _directory_fd(destination: Path) -> int:
    if os.name != "posix":
        raise FinalProtocolError("POSIX directory descriptor pinning is required")
    try:
        return os.open(destination.parent, os.O_RDONLY | os.O_DIRECTORY)
    except OSError as error:
        raise FinalProtocolError("POSIX directory descriptor pinning is unavailable") from error


def launch_final_evaluator(request: FinalEvaluatorLaunchRequest) -> FinalEvaluatorLaunch:
    destination = _normalized_path(request.destination)
    campaign_identity = _campaign_identity(request.token)
    authorization = verify_external_evaluator_authorization(
        ExternalEvaluatorPermissionRequest(
            request.permission.authorization_descriptor,
            request.token,
            request.proof.digest,
            destination,
        )
    )
    if authorization is None or request.permission.isolation != authorization.isolation:
        raise FinalProtocolError("validated evaluator permission is required to launch final evaluation")
    nonce = secrets.token_urlsafe(32)
    mac = hmac.new(_CAPABILITY_KEY, _capability_payload(request.permission, campaign_identity, request.proof, destination, nonce), hashlib.sha256).hexdigest()
    sink = AtomicResultSink(destination, nonce, mac)
    receipt = SinkReceiptHandle(nonce)
    _SINK_GRANTS[nonce] = _SinkGrant(request.permission, campaign_identity, request.proof.digest, destination, mac, sink, receipt, _directory_fd(destination))
    return FinalEvaluatorLaunch(sink, receipt)


def consume_sink_capability(context: SinkEvaluationContext) -> None:
    grant = _SINK_GRANTS.get(context.sink._nonce)
    expected_mac = hmac.new(_CAPABILITY_KEY, _capability_payload(context.permission, _campaign_identity(context.token), context.proof, context.sink.output_path, context.sink._nonce), hashlib.sha256).hexdigest()
    if grant is None or grant.sink is not context.sink or grant.permission is not context.permission or not hmac.compare_digest(context.sink._mac, expected_mac) or context.sink._mac != grant.mac or grant.campaign_identity != _campaign_identity(context.token) or grant.freeze_digest != context.proof.digest or grant.destination != context.sink.output_path:
        raise FinalProtocolError("final evaluator sink capability is invalid")
    if grant.consumed:
        raise FinalProtocolError("final evaluator sink capability was already consumed")
    if context.sink.output_path.exists():
        raise FinalProtocolError("result sink is write-once")
    grant.consumed = True


def write_final_result(sink: AtomicResultSink, report: bytes) -> None:
    grant = _SINK_GRANTS.get(sink._nonce)
    if grant is None or grant.sink is not sink or not grant.consumed:
        raise FinalProtocolError("final evaluator sink capability is invalid")
    directory_fd = grant.directory_fd
    if directory_fd is None:
        raise FinalProtocolError("POSIX directory descriptor pinning is required")
    try:
        _write_result_at(directory_fd, sink.output_path.name, sink.output_path.name + ".tmp", report)
    except OSError as error:
        raise FinalProtocolError("external result sink write failed") from error
    finally:
        os.close(directory_fd)
        grant.directory_fd = None
    grant.receipt = SinkReceipt(hashlib.sha256(report).hexdigest(), "written")


def _write_result_at(directory_fd: int, name: str, temporary: str, report: bytes) -> None:
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=directory_fd)
    with os.fdopen(descriptor, "wb") as output:
        output.write(report)
    os.replace(temporary, name, src_dir_fd=directory_fd, dst_dir_fd=directory_fd)


def read_sink_receipt(handle: SinkReceiptHandle) -> SinkReceipt:
    grant = _SINK_GRANTS.get(handle._nonce)
    if grant is None or grant.receipt_handle is not handle or grant.receipt is None:
        raise FinalProtocolError("final result receipt is unavailable")
    return grant.receipt


__all__ = ("AtomicResultSink", "CampaignToken", "ExternalEvaluatorPermission", "FinalEvaluatorLaunch", "FinalEvaluatorLaunchRequest", "SinkReceipt", "SinkReceiptHandle", "consume_sink_capability", "launch_final_evaluator", "read_sink_receipt", "write_final_result")
