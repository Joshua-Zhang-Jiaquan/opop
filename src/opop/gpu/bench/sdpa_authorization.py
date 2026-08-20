from __future__ import annotations

import base64
import binascii
import hashlib
import json
import os
from dataclasses import dataclass
from enum import StrEnum, unique
from pathlib import Path
from typing import Final

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from .sdpa_freeze import FinalProtocolError

_AUTHORIZATION_MAX_BYTES: Final = 1_024
_TRUSTED_EVALUATOR_PUBLIC_KEY = bytes.fromhex(
    "8aae3380aa1b98cd2140fac07fb2d3f8664fdb5ee9d973dbd33db81f5cea5a3c"
)


@unique
class PermissionState(StrEnum):
    AVAILABLE = "available"
    AWAITING_EXTERNAL_EVALUATOR_INPUTS = "awaiting_external_evaluator_inputs"


@dataclass(frozen=True, slots=True)
class IsolationProof:
    kind: str
    task7_capability_sha256: str

    @classmethod
    def synthetic(cls) -> IsolationProof:
        return cls("synthetic_test_only", "0" * 64)

    def valid(self) -> bool:
        return self.kind == "task7_evaluator" and len(self.task7_capability_sha256) == 64 and all(
            character in "0123456789abcdef" for character in self.task7_capability_sha256
        )


@dataclass(frozen=True, slots=True)
class ExternalEvaluatorPermission:
    authorization_descriptor: bytes | None = None
    isolation: IsolationProof | None = None

    @classmethod
    def synthetic(cls) -> ExternalEvaluatorPermission:
        return cls.unavailable()

    @classmethod
    def unavailable(cls) -> ExternalEvaluatorPermission:
        return cls()

    @property
    def state(self) -> PermissionState:
        if self.authorization_descriptor is None:
            return PermissionState.AWAITING_EXTERNAL_EVALUATOR_INPUTS
        return PermissionState.AVAILABLE

    @property
    def awaiting_external_evaluator_inputs(self) -> bool:
        return self.state is PermissionState.AWAITING_EXTERNAL_EVALUATOR_INPUTS


@dataclass(frozen=True, slots=True)
class CampaignToken:
    identifier: str
    journal_path: Path

    def consume(self) -> None:
        payload = (
            json.dumps({"campaign": self.identifier, "consumed": True}, separators=(",", ":"), sort_keys=True)
            + "\n"
        ).encode("ascii")
        try:
            with self.journal_path.open("xb") as journal:
                journal.write(payload)
        except FileExistsError as error:
            raise FinalProtocolError("primary campaign token was already consumed") from error


@dataclass(frozen=True, slots=True)
class ExternalEvaluatorPermissionRequest:
    authorization_descriptor: bytes | None
    token: CampaignToken
    freeze_digest: str
    destination: Path


@dataclass(frozen=True, slots=True)
class VerifiedExternalAuthorization:
    isolation: IsolationProof
    campaign_identity: str
    freeze_digest: str
    destination: Path


def _canonical(value: dict[str, int | str]) -> bytes:
    return (json.dumps(value, separators=(",", ":"), sort_keys=True) + "\n").encode("utf-8")


def _normalized_path(path: Path) -> Path:
    return path.resolve(strict=False)


def _campaign_identity(token: CampaignToken) -> str:
    return hashlib.sha256(
        _canonical({"identifier": token.identifier, "journal": str(_normalized_path(token.journal_path))})
    ).hexdigest()


def _read_external_authorization(descriptor: bytes) -> dict[str, int | str]:
    try:
        if len(descriptor) > _AUTHORIZATION_MAX_BYTES:
            raise ValueError("authorization descriptor is oversized")
        value = json.loads(descriptor.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
        raise FinalProtocolError("external evaluator authorization is invalid") from error
    if not isinstance(value, dict) or _canonical(value) != descriptor:
        raise FinalProtocolError("external evaluator authorization is invalid")
    claims = {key: value[key] for key in value if isinstance(value[key], (int, str))}
    if len(claims) != len(value):
        raise FinalProtocolError("external evaluator authorization is invalid")
    return claims


def verify_external_evaluator_authorization(
    request: ExternalEvaluatorPermissionRequest,
) -> VerifiedExternalAuthorization | None:
    if request.authorization_descriptor is None:
        return None
    authorization = _read_external_authorization(request.authorization_descriptor)
    required_fields = {
        "campaign_sha256",
        "destination",
        "evaluator_pid",
        "freeze_proof_sha256",
        "schema_version",
        "signature",
        "suite_id",
        "task7_capability_sha256",
    }
    if set(authorization) != required_fields:
        raise FinalProtocolError("external evaluator authorization is invalid")
    signature_text = authorization.pop("signature")
    if not isinstance(signature_text, str):
        raise FinalProtocolError("external evaluator authorization is invalid")
    try:
        signature = base64.b64decode(signature_text, validate=True)
        Ed25519PublicKey.from_public_bytes(_TRUSTED_EVALUATOR_PUBLIC_KEY).verify(signature, _canonical(authorization))
    except (binascii.Error, InvalidSignature, ValueError) as error:
        raise FinalProtocolError("external evaluator authorization is invalid") from error
    campaign_identity = _campaign_identity(request.token)
    destination = _normalized_path(request.destination)
    task7_digest = authorization["task7_capability_sha256"]
    valid_task7_digest = isinstance(task7_digest, str) and len(task7_digest) == 64 and all(
        character in "0123456789abcdef" for character in task7_digest
    )
    if (
        authorization["schema_version"] != 1
        or authorization["suite_id"] != "opop-sdpa-final-evaluator-v1"
        or authorization["evaluator_pid"] != os.getpid()
        or authorization["campaign_sha256"] != campaign_identity
        or authorization["freeze_proof_sha256"] != request.freeze_digest
        or authorization["destination"] != str(destination)
        or not valid_task7_digest
    ):
        raise FinalProtocolError("external evaluator authorization is invalid")
    assert isinstance(task7_digest, str)
    return VerifiedExternalAuthorization(
        IsolationProof("task7_evaluator", task7_digest), campaign_identity, request.freeze_digest, destination
    )
