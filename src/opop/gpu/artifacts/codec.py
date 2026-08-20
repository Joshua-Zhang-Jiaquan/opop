from __future__ import annotations

import base64
import hashlib
import json
from typing import Final, TypeAlias

from .errors import ArtifactDecodeError, ArtifactIntegrityError
from .records import ArtifactId, ArtifactKind, ArtifactRecord

SCHEMA: Final = "opop.gpu.artifact"
VERSION: Final = 1

JsonScalar: TypeAlias = str | int | float | bool | None
JsonValue: TypeAlias = JsonScalar | list["JsonValue"] | dict[str, "JsonValue"]


def canonical_json_bytes(value: JsonValue) -> bytes:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def sha256_id(data: bytes) -> ArtifactId:
    return ArtifactId(f"sha256:{hashlib.sha256(data).hexdigest()}")


def _envelope(kind: ArtifactKind, payload: bytes) -> bytes:
    return canonical_json_bytes(
        {
            "kind": kind.value,
            "payload_base64": base64.b64encode(payload).decode("ascii"),
            "schema": SCHEMA,
            "version": VERSION,
        },
    )


def make_artifact(kind: ArtifactKind, payload: bytes) -> ArtifactRecord:
    return ArtifactRecord(sha256_id(_envelope(kind, payload)), kind, payload)


def encode_artifact(record: ArtifactRecord) -> bytes:
    encoded = _envelope(record.kind, record.payload)
    expected = sha256_id(encoded)
    if expected != record.content_id:
        raise ArtifactIntegrityError(record.content_id, "record content ID does not match canonical bytes")
    return encoded


def decode_artifact(document: bytes) -> ArtifactRecord:
    try:
        value = json.loads(document)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ArtifactDecodeError("malformed canonical JSON") from error
    if not isinstance(value, dict) or set(value) != {"kind", "payload_base64", "schema", "version"}:
        raise ArtifactDecodeError("envelope fields do not match schema")
    if value["schema"] != SCHEMA or value["version"] != VERSION:
        raise ArtifactDecodeError("schema or version mismatch")
    try:
        kind = ArtifactKind(value["kind"])
        payload = base64.b64decode(value["payload_base64"], validate=True)
    except (ValueError, TypeError) as error:
        raise ArtifactDecodeError("invalid kind or payload encoding") from error
    record = make_artifact(kind, payload)
    if encode_artifact(record) != document:
        raise ArtifactDecodeError("artifact bytes are not canonical")
    return record


def payload_id(record: ArtifactRecord) -> ArtifactId:
    return sha256_id(record.payload)
