from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Literal


VENDOR_BYTES_BLOCKER: Final = "awaiting_audited_vendor_bytes_and_sandbox"
SYNTHETIC_FIXTURE_KIND: Final = "synthetic_fixture"
PINNED_RELEASE_KIND: Final = "pinned_release"
ReleaseKind = Literal["synthetic_fixture", "pinned_release"]


@dataclass(frozen=True, slots=True)
class DoneClaim:
    release_kind: ReleaseKind
    source_manifest_digest: str
    fixture_identity: str


def parse_release_kind(value: str) -> ReleaseKind:
    match value:
        case "synthetic_fixture":
            return SYNTHETIC_FIXTURE_KIND
        case "pinned_release":
            return PINNED_RELEASE_KIND
        case _:
            raise ValueError("release_kind is not supported")


def source_manifest_digest(source_checkpoint: dict[str, int | str]) -> str:
    from hashlib import sha256
    from json import dumps

    payload = {"checkpoint": source_checkpoint, "schema": "opop.laces.source-manifest", "version": 1}
    return sha256(dumps(payload, allow_nan=False, ensure_ascii=True, separators=(",", ":"), sort_keys=True).encode()).hexdigest()


def synthetic_fixture_identity(
    config: dict[str, int | str | float | bool | None],
    source_checkpoint: dict[str, int | str],
    tensor_records: list[dict[str, object]],
    vocabulary: dict[str, int],
) -> str:
    from hashlib import sha256
    from json import dumps

    payload = {"config": config, "source": source_checkpoint, "tensors": tensor_records, "tokenizer": vocabulary}
    return sha256(dumps(payload, allow_nan=False, ensure_ascii=True, separators=(",", ":"), sort_keys=True).encode()).hexdigest()
