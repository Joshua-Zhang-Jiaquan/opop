from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import TypeAlias

from opop.gpu.contracts import ContentId

JsonScalar: TypeAlias = str | int | float | bool | None
JsonValue: TypeAlias = JsonScalar | list["JsonValue"] | dict[str, "JsonValue"]


def digest_json(schema: str, payload: JsonValue) -> ContentId:
    envelope = {"payload": payload, "schema": schema, "version": 1}
    encoded = json.dumps(
        envelope,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return ContentId(f"sha256:{hashlib.sha256(encoded).hexdigest()}")


def summary_digest(name: str, facts: Mapping[str, JsonValue]) -> ContentId:
    return digest_json(f"opop.gpu.verify.{name}", dict(facts))
