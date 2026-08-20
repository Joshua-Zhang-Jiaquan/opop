"""CO/IP one-shot final-evaluation freeze (plan task 24).

Creates ONE immutable freeze record binding everything the final held-out
evaluation depends on — the accepted harness ID, the method code/config hashes,
the matrix factors, the registry lock, the thesis thresholds, the
dependency/toolchain IDs, and the claim schema — into a single content-addressed
``freeze_id``. The contract mirrors :mod:`opop.gpu.bench.sdpa_freeze`:

* any single-field drift changes the ``freeze_id`` (and :func:`validate_freeze`
  rejects a tampered record);
* the record is written as canonical JSON and must reload byte-identical;
* the held-out entitlement is consume-once: the first :func:`consume_entitlement`
  exclusively creates its ledger, and every later consumption (or an
  :func:`assert_entitlement_available` check after consumption) raises.

After a freeze is written and its entitlement consumed, the CO/IP improvement
loops are closed — no further tuning may touch the frozen methods, splits, or
thresholds.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

__all__ = [
    "ENTITLEMENT_SCHEMA",
    "FREEZE_SCHEMA",
    "FREEZE_VERSION",
    "EntitlementConsumedError",
    "FreezeError",
    "assert_entitlement_available",
    "build_freeze",
    "consume_entitlement",
    "freeze_id",
    "load_freeze",
    "validate_freeze",
    "write_freeze",
]

FREEZE_SCHEMA: Final = "opop.coip.freeze"
FREEZE_VERSION: Final = 1
ENTITLEMENT_SCHEMA: Final = "opop.coip.heldout.entitlement"

#: The bound fields whose canonical JSON the freeze_id commits to.
_BOUND_FIELDS: Final[tuple[str, ...]] = (
    "accepted_harness_id",
    "method_hashes",
    "matrix_factors",
    "registry_lock",
    "thresholds",
    "dependencies",
    "claim_schema",
)


class FreezeError(RuntimeError):
    """Raised when the freeze record is missing, tampered, or drifted."""


class EntitlementConsumedError(FreezeError):
    """Raised when the consume-once held-out entitlement is already consumed."""


def _canonical(value: Mapping[str, Any]) -> bytes:
    """Return the canonical (sorted, compact, newline-terminated) JSON bytes."""
    return (
        json.dumps(value, allow_nan=False, separators=(",", ":"), sort_keys=True) + "\n"
    ).encode("utf-8")


def freeze_id(bound: Mapping[str, Any]) -> str:
    """Return the content-addressed freeze ID over the bound fields."""
    payload = {
        "bound": {field: bound[field] for field in _BOUND_FIELDS},
        "schema": FREEZE_SCHEMA,
        "version": FREEZE_VERSION,
    }
    return hashlib.sha256(_canonical(payload)).hexdigest()


def build_freeze(bound: Mapping[str, Any]) -> dict[str, Any]:
    """Build the immutable freeze record from the bound fields.

    Raises:
        FreezeError: If any bound field is missing.
    """
    missing = [field for field in _BOUND_FIELDS if field not in bound]
    if missing:
        raise FreezeError(f"freeze is missing bound field(s): {missing}")
    return {
        "schema": FREEZE_SCHEMA,
        "version": FREEZE_VERSION,
        "freeze_id": freeze_id(bound),
        "bound": {field: bound[field] for field in _BOUND_FIELDS},
    }


def validate_freeze(freeze: Mapping[str, Any]) -> None:
    """Re-derive the freeze ID from the bound fields; reject any drift.

    Raises:
        FreezeError: If the record is malformed or its freeze_id drifted.
    """
    bound = freeze.get("bound")
    if not isinstance(bound, Mapping):
        raise FreezeError("freeze record has no bound-field mapping")
    missing = [field for field in _BOUND_FIELDS if field not in bound]
    if missing:
        raise FreezeError(f"freeze record is missing bound field(s): {missing}")
    expected = freeze_id(bound)
    if freeze.get("freeze_id") != expected:
        raise FreezeError(
            f"freeze_id drifted: recorded {freeze.get('freeze_id')!r} != recomputed {expected!r}"
        )


def write_freeze(freeze: Mapping[str, Any], path: str | Path) -> None:
    """Write the freeze record as canonical JSON (byte-identical on re-write)."""
    validate_freeze(freeze)
    target = Path(path)
    if target.parent and not target.parent.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(_canonical(freeze))


def load_freeze(path: str | Path) -> dict[str, Any]:
    """Load a freeze record, refusing non-canonical bytes and drifted IDs.

    Raises:
        FreezeError: If the file is absent, non-canonical, or drifted.
    """
    source = Path(path)
    if not source.is_file():
        raise FreezeError(f"freeze record not found: {source}")
    raw = source.read_bytes()
    try:
        freeze: Any = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise FreezeError(f"freeze record is not valid JSON: {exc}") from exc
    if not isinstance(freeze, Mapping):
        raise FreezeError("freeze record root must be a mapping")
    if _canonical(freeze) != raw:
        raise FreezeError("freeze record bytes are not canonical (byte drift)")
    validate_freeze(freeze)
    return dict(freeze)


def consume_entitlement(freeze_id_value: str, ledger_path: str | Path) -> None:
    """Consume the one-shot held-out entitlement (exactly once).

    Raises:
        EntitlementConsumedError: If the entitlement ledger already exists.
    """
    ledger = Path(ledger_path)
    payload = _canonical(
        {
            "schema": ENTITLEMENT_SCHEMA,
            "freeze_id": freeze_id_value,
            "consumed": True,
        }
    )
    if ledger.parent and not ledger.parent.exists():
        ledger.parent.mkdir(parents=True, exist_ok=True)
    try:
        with ledger.open("xb") as handle:
            handle.write(payload)
    except FileExistsError as exc:
        raise EntitlementConsumedError(
            f"held-out entitlement already consumed (one-shot): {ledger}"
        ) from exc


def assert_entitlement_available(ledger_path: str | Path) -> None:
    """Assert the held-out entitlement has NOT yet been consumed.

    Raises:
        EntitlementConsumedError: If the entitlement ledger already exists.
    """
    ledger = Path(ledger_path)
    if ledger.exists():
        raise EntitlementConsumedError(
            f"held-out entitlement already consumed (one-shot): {ledger}"
        )
