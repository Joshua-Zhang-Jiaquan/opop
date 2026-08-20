"""Tests for the CO/IP one-shot final-evaluation freeze (plan task 24).

Covers the freeze contract: one immutable record binding the accepted harness
ID, method code/config hashes, matrix factors, registry lock, thresholds,
dependency/toolchain IDs, and claim schema into a single freeze ID; single-field
drift changes the ID and validation rejects; the consume-once held-out
entitlement refuses a second consumption; and the freeze proof reloads
byte-identical.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from opop.experiments.coip_freeze import (
    EntitlementConsumedError,
    FreezeError,
    assert_entitlement_available,
    build_freeze,
    consume_entitlement,
    freeze_id,
    load_freeze,
    validate_freeze,
    write_freeze,
)


def _bound() -> dict:
    return {
        "accepted_harness_id": "harness-abc123",
        "method_hashes": {"opop": "sha256:m1", "scip-default": "sha256:m2"},
        "matrix_factors": {
            "ablations": ["scip_default", "params_only", "full_opop"],
            "seeds": [0, 1, 2, 3, 4],
            "time_limits": [30.0],
        },
        "registry_lock": "sha256:lock",
        "thresholds": {"T1_improvement": 0.10, "T2_efficiency": 0.30},
        "dependencies": {"pyscipopt": "6.2.1", "python": "3.12.11"},
        "claim_schema": "opop.thesis.claims.v1",
    }


def test_freeze_id_is_deterministic() -> None:
    a = build_freeze(_bound())
    b = build_freeze(_bound())
    assert a["freeze_id"] == b["freeze_id"]
    assert freeze_id(a["bound"]) == a["freeze_id"]


def test_single_field_drift_changes_freeze_id() -> None:
    original = build_freeze(_bound())
    drifted_bound = _bound()
    drifted_bound["thresholds"]["T1_improvement"] = 0.20  # drift one field
    drifted = build_freeze(drifted_bound)
    assert drifted["freeze_id"] != original["freeze_id"]


def test_validate_freeze_rejects_drift() -> None:
    freeze = build_freeze(_bound())
    validate_freeze(freeze)  # intact -> ok
    freeze["bound"]["registry_lock"] = "sha256:TAMPERED"
    with pytest.raises(FreezeError):
        validate_freeze(freeze)


def test_freeze_reloads_byte_identical(tmp_path: Path) -> None:
    freeze = build_freeze(_bound())
    path = tmp_path / "coip_freeze.json"
    write_freeze(freeze, path)
    raw_before = path.read_bytes()
    reloaded = load_freeze(path)
    assert reloaded == freeze
    assert path.read_bytes() == raw_before  # byte-identical on disk


def test_load_freeze_rejects_non_canonical_bytes(tmp_path: Path) -> None:
    freeze = build_freeze(_bound())
    path = tmp_path / "coip_freeze.json"
    write_freeze(freeze, path)
    tampered = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps(tampered, indent=4) + "\n", encoding="utf-8")  # reformat = drift
    with pytest.raises(FreezeError):
        load_freeze(path)


def test_entitlement_consume_once(tmp_path: Path) -> None:
    freeze = build_freeze(_bound())
    ledger = tmp_path / "heldout_entitlement.json"
    consume_entitlement(freeze["freeze_id"], ledger)
    assert ledger.is_file()
    with pytest.raises(EntitlementConsumedError):
        consume_entitlement(freeze["freeze_id"], ledger)


def test_assert_entitlement_available(tmp_path: Path) -> None:
    freeze = build_freeze(_bound())
    ledger = tmp_path / "heldout_entitlement.json"
    assert_entitlement_available(ledger)  # not yet consumed -> ok
    consume_entitlement(freeze["freeze_id"], ledger)
    with pytest.raises(EntitlementConsumedError):
        assert_entitlement_available(ledger)
