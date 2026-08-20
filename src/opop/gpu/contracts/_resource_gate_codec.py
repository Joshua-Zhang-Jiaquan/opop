from __future__ import annotations

import hashlib
import json

from ._decode import EnumValue, Reader, parse_json
from .errors import MalformedContractError
from .ids import ContentId
from .resource_gates import (
    ResourceClaimCeiling,
    ResourceGateClosedReason,
    ResourceGateId,
    ResourceGateResult,
    ResourceGateStatus,
)


def gate_result_json_bytes(result: ResourceGateResult) -> bytes:
    document = {
        "gate": str(result.gate),
        "status": str(result.status),
        "reason": None if result.reason is None else str(result.reason),
        "detail": result.detail,
        "claim_ceiling": str(result.claim_ceiling),
    }
    encoded = json.dumps(
        document, allow_nan=False, ensure_ascii=True, separators=(",", ":"), sort_keys=True
    )
    return encoded.encode("utf-8")


def gate_result_id(result: ResourceGateResult) -> ContentId:
    digest = hashlib.sha256(gate_result_json_bytes(result)).hexdigest()
    return ContentId(f"sha256:{digest}")


def _optional_enum(reader: Reader, name: str, enum_type: type[EnumValue]) -> EnumValue | None:
    value = reader.optional_string(name)
    if value is None:
        return None
    try:
        return enum_type(value)
    except ValueError:
        raise MalformedContractError(f"unknown {reader.path}.{name} value {value!r}") from None


def decode_gate_result(document: str | bytes) -> ResourceGateResult:
    reader = Reader.exact(
        parse_json(document), "$", ("gate", "status", "reason", "detail", "claim_ceiling")
    )
    return ResourceGateResult(
        gate=reader.enum("gate", ResourceGateId),
        status=reader.enum("status", ResourceGateStatus),
        reason=_optional_enum(reader, "reason", ResourceGateClosedReason),
        detail=reader.string("detail"),
        claim_ceiling=reader.enum("claim_ceiling", ResourceClaimCeiling),
    )
