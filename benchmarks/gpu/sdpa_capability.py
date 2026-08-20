from __future__ import annotations

import base64
import binascii
import hashlib
import json
import os
import stat
from pathlib import Path
from typing import Literal, TypeAlias, TypedDict

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

HERE = Path(__file__).resolve().parent
PUBLIC_PROTOCOL_PATH = HERE / "sdpa-public-protocol-v1.json"
_CAPABILITY_MAX_BYTES = 1_024
_TRUSTED_EVALUATOR_PUBLIC_KEY = bytes.fromhex(
    "8aae3380aa1b98cd2140fac07fb2d3f8664fdb5ee9d973dbd33db81f5cea5a3c"
)

JsonScalar: TypeAlias = None | bool | int | float | str
JsonValue: TypeAlias = JsonScalar | list["JsonValue"] | dict[str, "JsonValue"]
JsonObject: TypeAlias = dict[str, JsonValue]
Actor: TypeAlias = Literal["sealer", "evaluator", "search", "autoresearch"]


class HeldOutSuiteAccessError(PermissionError):
    pass


class FreezeProof(TypedDict):
    promotion_closed: bool
    source_sha256: str
    registries_sha256: str
    portfolio_sha256: str


class EvaluatorCapabilityClaims(TypedDict):
    schema_version: int
    suite_id: str
    evaluator_pid: int
    public_protocol_sha256: str
    final_vault_sha256: str
    freeze_proof_sha256: str


def _canonical_bytes(value: JsonValue) -> bytes:
    return (
        json.dumps(value, ensure_ascii=True, allow_nan=False, separators=(",", ":"), sort_keys=True)
        + "\n"
    ).encode()


def _sha256_hex(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _load_json(path: Path) -> JsonObject:
    value: JsonValue = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise HeldOutSuiteAccessError("held-out suite access denied")
    return value


def _freeze_proof_digest(freeze_proof: FreezeProof | None) -> str:
    if freeze_proof is None or freeze_proof.get("promotion_closed") is not True:
        raise HeldOutSuiteAccessError("held-out suite access denied")
    required_fields = {
        "promotion_closed",
        "source_sha256",
        "registries_sha256",
        "portfolio_sha256",
    }
    hashes = (
        freeze_proof.get("source_sha256"),
        freeze_proof.get("registries_sha256"),
        freeze_proof.get("portfolio_sha256"),
    )
    if set(freeze_proof) != required_fields or any(
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
        for value in hashes
    ):
        raise HeldOutSuiteAccessError("held-out suite access denied")
    proof_payload: JsonObject = {
        "promotion_closed": freeze_proof["promotion_closed"],
        "source_sha256": freeze_proof["source_sha256"],
        "registries_sha256": freeze_proof["registries_sha256"],
        "portfolio_sha256": freeze_proof["portfolio_sha256"],
    }
    return _sha256_hex(_canonical_bytes(proof_payload))


def _read_capability(evaluator_capability: int) -> JsonObject:
    try:
        descriptor_stat = os.fstat(evaluator_capability)
        if not stat.S_ISREG(descriptor_stat.st_mode):
            raise HeldOutSuiteAccessError("held-out suite access denied")
        duplicate = os.dup(evaluator_capability)
        with os.fdopen(duplicate, "rb") as capability_file:
            capability_file.seek(0)
            raw = capability_file.read(_CAPABILITY_MAX_BYTES + 1)
        if len(raw) > _CAPABILITY_MAX_BYTES:
            raise HeldOutSuiteAccessError("held-out suite access denied")
        value: JsonValue = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
        raise HeldOutSuiteAccessError("held-out suite access denied") from error
    if not isinstance(value, dict) or _canonical_bytes(value) != raw:
        raise HeldOutSuiteAccessError("held-out suite access denied")
    return value


def _verify_capability(
    evaluator_capability: int | None,
    freeze_proof_sha256: str,
) -> EvaluatorCapabilityClaims:
    if evaluator_capability is None:
        raise HeldOutSuiteAccessError("held-out suite access denied")
    capability = _read_capability(evaluator_capability)
    required_fields = {
        "schema_version",
        "suite_id",
        "evaluator_pid",
        "public_protocol_sha256",
        "final_vault_sha256",
        "freeze_proof_sha256",
        "signature",
    }
    if set(capability) != required_fields:
        raise HeldOutSuiteAccessError("held-out suite access denied")
    signature_text = capability.get("signature")
    final_vault_sha256 = capability.get("final_vault_sha256")
    public_protocol_sha256 = capability.get("public_protocol_sha256")
    expected_protocol_sha256 = _sha256_hex(_canonical_bytes(_load_json(PUBLIC_PROTOCOL_PATH)))
    valid_final_digest = (
        isinstance(final_vault_sha256, str)
        and len(final_vault_sha256) == 64
        and all(character in "0123456789abcdef" for character in final_vault_sha256)
    )
    if (
        not isinstance(signature_text, str)
        or capability.get("schema_version") != 2
        or capability.get("suite_id") != "sdpa-final-v1"
        or capability.get("evaluator_pid") != os.getpid()
        or public_protocol_sha256 != expected_protocol_sha256
        or capability.get("freeze_proof_sha256") != freeze_proof_sha256
        or not valid_final_digest
    ):
        raise HeldOutSuiteAccessError("held-out suite access denied")
    assert isinstance(public_protocol_sha256, str)
    assert isinstance(final_vault_sha256, str)
    claims: EvaluatorCapabilityClaims = {
        "schema_version": 2,
        "suite_id": "sdpa-final-v1",
        "evaluator_pid": os.getpid(),
        "public_protocol_sha256": public_protocol_sha256,
        "final_vault_sha256": final_vault_sha256,
        "freeze_proof_sha256": freeze_proof_sha256,
    }
    try:
        signature = base64.b64decode(signature_text, validate=True)
        Ed25519PublicKey.from_public_bytes(_TRUSTED_EVALUATOR_PUBLIC_KEY).verify(
            signature,
            _canonical_bytes(claims),
        )
    except (binascii.Error, InvalidSignature, ValueError) as error:
        raise HeldOutSuiteAccessError("held-out suite access denied") from error
    return claims


def authorize_final_execution(
    actor: Actor,
    freeze_proof: FreezeProof | None,
    evaluator_capability: int | None,
) -> EvaluatorCapabilityClaims:
    """Authorize only a descriptor inherited from the evaluator authority.

    The launcher keeps the Ed25519 signing key outside this repository and signs
    the child PID, canonical freeze proof, public protocol, and sealed vault hash.
    """
    match actor:
        case "search" | "autoresearch" | "sealer":
            raise HeldOutSuiteAccessError("held-out suite access denied")
        case "evaluator":
            proof_digest = _freeze_proof_digest(freeze_proof)
            return _verify_capability(
                evaluator_capability,
                proof_digest,
            )
        case _:
            raise HeldOutSuiteAccessError("held-out suite access denied")
