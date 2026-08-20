from __future__ import annotations

import hashlib
import json
import os
import stat
from itertools import product
from pathlib import Path
from typing import Literal, NamedTuple, TypeAlias

from sdpa_capability import Actor, FreezeProof, HeldOutSuiteAccessError, authorize_final_execution

__all__ = ("HeldOutSuiteAccessError", "authorize_final_execution")

HERE = Path(__file__).resolve().parent
PUBLIC_PROTOCOL_PATH = HERE / "sdpa-public-protocol-v1.json"
TUNING_MANIFEST_PATH = HERE / "sdpa-tuning-v1.json"
_FINAL_VAULT_MAX_BYTES = 16 * 1024 * 1024

JsonScalar: TypeAlias = None | bool | int | float | str
JsonValue: TypeAlias = JsonScalar | list["JsonValue"] | dict[str, "JsonValue"]
JsonObject: TypeAlias = dict[str, JsonValue]
SuiteName: TypeAlias = Literal["tuning", "final"]


class SuiteIntegrityError(RuntimeError):
    pass


class Axes(NamedTuple):
    dtype: str
    causal: bool
    q_heads: int
    kv_heads: int
    batch: int
    seqlen: int
    head_dim: int
    phase: str


class Case(NamedTuple):
    case_id: str
    architecture: str
    axes: Axes


def _load_json(path: Path) -> JsonObject:
    value: JsonValue = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise SuiteIntegrityError("suite document must be a JSON object")
    return value


def canonical_bytes(value: JsonValue) -> bytes:
    return (
        json.dumps(value, ensure_ascii=True, allow_nan=False, separators=(",", ":"), sort_keys=True)
        + "\n"
    ).encode()


def sha256_hex(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def public_protocol_hash() -> str:
    return sha256_hex(canonical_bytes(_load_json(PUBLIC_PROTOCOL_PATH)))


def _shapes(suite: SuiteName) -> tuple[tuple[int, int], ...]:
    match suite:
        case "final":
            return ((1, 128), (4, 512), (2, 2048), (1, 4096))
        case "tuning":
            return tuple(product((1, 2), (256, 1024)))


def enumerate_cases(suite: SuiteName, architecture: str) -> tuple[Case, ...]:
    if not architecture:
        raise SuiteIntegrityError("architecture binding is required")
    prefix = f"sdpa-{suite}-v1"
    axes = (
        Axes(dtype, causal, q_heads, kv_heads, batch, seqlen, head_dim, phase)
        for dtype, causal, (q_heads, kv_heads), (batch, seqlen), head_dim, phase in product(
            ("fp16", "bf16"),
            (False, True),
            ((16, 16), (16, 4)),
            _shapes(suite),
            (64, 128),
            ("forward", "forward_backward"),
        )
    )
    return tuple(
        Case(f"{prefix}-{index:03d}", architecture, case_axes)
        for index, case_axes in enumerate(axes)
    )


def _integrity_error() -> SuiteIntegrityError:
    return SuiteIntegrityError("final suite integrity check failed")


def _read_final_descriptor(vault_descriptor: int) -> bytes:
    try:
        descriptor_stat = os.fstat(vault_descriptor)
        if not stat.S_ISREG(descriptor_stat.st_mode):
            raise _integrity_error()
        duplicate = os.dup(vault_descriptor)
        with os.fdopen(duplicate, "rb") as vault_file:
            vault_file.seek(0)
            raw = vault_file.read(_FINAL_VAULT_MAX_BYTES + 1)
    except (OSError, ValueError) as error:
        raise _integrity_error() from error
    if len(raw) > _FINAL_VAULT_MAX_BYTES:
        raise _integrity_error()
    return raw


def _validated_final_vault(raw: bytes, expected_sha256: str) -> JsonObject:
    if sha256_hex(raw) != expected_sha256:
        raise _integrity_error()
    try:
        value: JsonValue = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise _integrity_error() from error
    if not isinstance(value, dict) or canonical_bytes(value) != raw:
        raise _integrity_error()
    required_root = {"schema_version", "suite_id", "protocol_sha256", "protocol", "cases"}
    cases = value.get("cases")
    if (
        set(value) != required_root
        or value.get("schema_version") != 1
        or value.get("suite_id") != "sdpa-final-v1"
        or value.get("protocol_sha256") != public_protocol_hash()
        or not isinstance(value.get("protocol"), dict)
        or not isinstance(cases, list)
        or len(cases) != 128
        or not all(isinstance(case, dict) for case in cases)
    ):
        raise _integrity_error()
    required_case = {"case_id", "axes", "seeds", "tensors", "executables", "timings", "results"}
    case_ids = [case.get("case_id") for case in cases]
    expected_ids = {case.case_id for case in enumerate_cases("final", "evaluator_environment")}
    valid_fields = all(
        set(case) == required_case
        and isinstance(case.get("axes"), dict)
        and isinstance(case.get("seeds"), list)
        and len(case["seeds"]) == 3
        and all(isinstance(seed, dict) for seed in case["seeds"])
        and isinstance(case.get("tensors"), list)
        and len(case["tensors"]) == 4
        and all(isinstance(tensor, dict) for tensor in case["tensors"])
        and isinstance(case.get("executables"), list)
        and len(case["executables"]) >= 2
        and all(isinstance(executable, dict) for executable in case["executables"])
        and isinstance(case.get("timings"), dict)
        and isinstance(case.get("results"), dict)
        for case in cases
    )
    if not valid_fields or set(case_ids) != expected_ids or len(set(case_ids)) != 128:
        raise _integrity_error()
    return value


def verify_final_vault_bytes(raw: bytes, expected_sha256: str) -> None:
    _validated_final_vault(raw, expected_sha256)


def load_final_vault(
    vault_descriptor: int,
    *,
    actor: Actor,
    freeze_proof: FreezeProof | None,
    evaluator_capability: int | None,
) -> JsonObject:
    claims = authorize_final_execution(actor, freeze_proof, evaluator_capability)
    raw = _read_final_descriptor(vault_descriptor)
    return _validated_final_vault(raw, claims["final_vault_sha256"])
