from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Final

FREEZE_SCHEMA: Final = "opop.gpu.sdpa.freeze"
FREEZE_VERSION: Final = 2


class FinalProtocolError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class ArtifactInputs:
    portfolio: bytes | Path
    source: bytes | Path
    registry: bytes | Path
    config: bytes | Path
    environment: bytes | Path
    report: bytes | Path
    binary: bytes | Path
    journal_path: Path


@dataclass(frozen=True, slots=True)
class HashBundle:
    portfolio: str
    source: str
    registry: str
    config: str
    environment: str
    report: str
    binary: str

    def values(self) -> tuple[str, ...]:
        return (
            self.portfolio,
            self.source,
            self.registry,
            self.config,
            self.environment,
            self.report,
            self.binary,
        )


@dataclass(frozen=True, slots=True)
class FreezeProof:
    hashes: HashBundle
    promotion_closed: bool
    digest: str


def _bytes(value: bytes | Path) -> bytes:
    if isinstance(value, bytes):
        return value
    if not value.is_file():
        raise FinalProtocolError("freeze artifact must be a regular file")
    return value.read_bytes()


def _canonical(value: dict[str, bool | int | str | list[str]]) -> bytes:
    return (json.dumps(value, allow_nan=False, separators=(",", ":"), sort_keys=True) + "\n").encode(
        "ascii"
    )


def _immutable_portfolio(raw: bytes) -> None:
    try:
        value = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise FinalProtocolError("frozen dispatch portfolio must be canonical JSON") from error
    if (
        not isinstance(value, dict)
        or set(value) != {"dispatches", "schema_version", "state"}
        or value.get("schema_version") != 1
        or value.get("state") != "frozen"
        or not isinstance(value.get("dispatches"), list)
        or _canonical(value) != raw
    ):
        raise FinalProtocolError("frozen dispatch portfolio is invalid or mutable")


def _proof_digest(hashes: HashBundle) -> str:
    return hashlib.sha256(
        _canonical(
            {
                "hashes": list(hashes.values()),
                "promotion_closed": True,
                "schema": FREEZE_SCHEMA,
                "version": FREEZE_VERSION,
            }
        )
    ).hexdigest()


def freeze_portfolio(inputs: ArtifactInputs) -> FreezeProof:
    artifacts = tuple(
        _bytes(value)
        for value in (
            inputs.portfolio,
            inputs.source,
            inputs.registry,
            inputs.config,
            inputs.environment,
            inputs.report,
            inputs.binary,
        )
    )
    _immutable_portfolio(artifacts[0])
    hashes = HashBundle(*(hashlib.sha256(value).hexdigest() for value in artifacts))
    proof = FreezeProof(hashes, True, _proof_digest(hashes))
    payload = _canonical(
        {
            "digest": proof.digest,
            "promotion_closed": True,
            "schema": FREEZE_SCHEMA,
            "version": FREEZE_VERSION,
        }
    )
    try:
        with inputs.journal_path.open("xb") as journal:
            journal.write(payload)
    except FileExistsError as error:
        raise FinalProtocolError("promotion closure journal already exists") from error
    return proof


def validate_freeze_proof(proof: FreezeProof, inputs: ArtifactInputs) -> None:
    artifacts = tuple(
        _bytes(value)
        for value in (
            inputs.portfolio,
            inputs.source,
            inputs.registry,
            inputs.config,
            inputs.environment,
            inputs.report,
            inputs.binary,
        )
    )
    _immutable_portfolio(artifacts[0])
    actual = HashBundle(*(hashlib.sha256(value).hexdigest() for value in artifacts))
    if not proof.promotion_closed or proof.hashes != actual or proof.digest != _proof_digest(actual):
        raise FinalProtocolError("freeze proof is missing, tampered, or drifted")
    expected = _canonical(
        {
            "digest": proof.digest,
            "promotion_closed": True,
            "schema": FREEZE_SCHEMA,
            "version": FREEZE_VERSION,
        }
    )
    try:
        journal = inputs.journal_path.read_bytes()
    except OSError as error:
        raise FinalProtocolError("promotion closure journal is unavailable") from error
    if journal != expected:
        raise FinalProtocolError("promotion closure journal is invalid")
