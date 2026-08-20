from __future__ import annotations

import base64
import hashlib
import importlib
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import ModuleType

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

REPO = Path(__file__).resolve().parents[2]
GPU_BENCHMARKS = REPO / "benchmarks" / "gpu"
PROTOCOL_PATH = GPU_BENCHMARKS / "sdpa_protocol.py"
sys.path.insert(0, str(GPU_BENCHMARKS))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sdpa_vault_fixture import canonical_bytes, synthetic_vault  # noqa: E402


def _protocol() -> ModuleType:
    spec = importlib.util.spec_from_file_location("sdpa_protocol", PROTOCOL_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _freeze_proof(fill: str) -> dict[str, bool | str]:
    return {
        "promotion_closed": True,
        "source_sha256": fill * 64,
        "registries_sha256": fill * 64,
        "portfolio_sha256": fill * 64,
    }


def _trusted_key(monkeypatch: pytest.MonkeyPatch) -> Ed25519PrivateKey:
    private_key = Ed25519PrivateKey.generate()
    public_key = private_key.public_key().public_bytes(
        serialization.Encoding.Raw,
        serialization.PublicFormat.Raw,
    )
    capability_module = importlib.import_module("sdpa_capability")
    monkeypatch.setattr(capability_module, "_TRUSTED_EVALUATOR_PUBLIC_KEY", public_key)
    return private_key


def _write_capability(
    protocol: ModuleType,
    path: Path,
    proof: dict[str, bool | str],
    private_key: Ed25519PrivateKey,
    vault_bytes: bytes,
) -> None:
    claims = {
        "schema_version": 2,
        "suite_id": "sdpa-final-v1",
        "evaluator_pid": os.getpid(),
        "public_protocol_sha256": protocol.public_protocol_hash(),
        "final_vault_sha256": hashlib.sha256(vault_bytes).hexdigest(),
        "freeze_proof_sha256": hashlib.sha256(canonical_bytes(proof)).hexdigest(),
    }
    capability = {
        **claims,
        "signature": base64.b64encode(private_key.sign(canonical_bytes(claims))).decode("ascii"),
    }
    path.write_bytes(canonical_bytes(capability))


@pytest.mark.parametrize("actor", ["search", "autoresearch", "sealer", "intruder"])
def test_unauthorized_actor_is_denied_before_vault_descriptor_io(actor: str) -> None:
    # Given an invalid descriptor that would fail if touched.
    protocol = _protocol()

    # When a non-evaluator requests final records.
    # Then generic authorization denial occurs before vault I/O.
    with pytest.raises(protocol.HeldOutSuiteAccessError, match="^held-out suite access denied$"):
        protocol.load_final_vault(
            -1, actor=actor, freeze_proof=None, evaluator_capability=None
        )


def test_invalid_or_missing_capability_is_denied_before_vault_io(tmp_path: Path) -> None:
    # Given a valid-looking proof and a forged capability descriptor.
    protocol = _protocol()
    proof = _freeze_proof("1")
    forged = tmp_path / "forged.capability"
    forged.write_bytes(canonical_bytes({"signature": base64.b64encode(bytes(64)).decode()}))

    # When the evaluator presents the forged descriptor with an invalid vault descriptor.
    with forged.open("rb") as capability_file:
        # Then capability denial wins over any vault descriptor error.
        with pytest.raises(protocol.HeldOutSuiteAccessError, match="^held-out suite access denied$"):
            protocol.load_final_vault(
                -1,
                actor="evaluator",
                freeze_proof=proof,
                evaluator_capability=capability_file.fileno(),
            )


def test_proof_replay_is_denied_before_vault_io(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given a signed capability bound to a different freeze proof.
    protocol = _protocol()
    vault_bytes = canonical_bytes(synthetic_vault(protocol))
    capability_path = tmp_path / "evaluator.capability"
    _write_capability(protocol, capability_path, _freeze_proof("1"), _trusted_key(monkeypatch), vault_bytes)

    # When it is replayed with another proof and an invalid vault descriptor.
    with capability_path.open("rb") as capability_file:
        # Then replay is denied before vault I/O.
        with pytest.raises(protocol.HeldOutSuiteAccessError, match="^held-out suite access denied$"):
            protocol.load_final_vault(
                -1,
                actor="evaluator",
                freeze_proof=_freeze_proof("2"),
                evaluator_capability=capability_file.fileno(),
            )


def test_authorized_descriptor_loads_synthetic_external_vault(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given opaque canonical bytes and an evaluator-signed exact digest.
    protocol = _protocol()
    proof = _freeze_proof("1")
    vault_bytes = canonical_bytes(synthetic_vault(protocol))
    vault_path = tmp_path / "external.vault"
    vault_path.write_bytes(vault_bytes)
    capability_path = tmp_path / "evaluator.capability"
    _write_capability(protocol, capability_path, proof, _trusted_key(monkeypatch), vault_bytes)

    # When both already-open descriptors are presented.
    with vault_path.open("rb") as vault_file, capability_path.open("rb") as capability_file:
        loaded = protocol.load_final_vault(
            vault_file.fileno(),
            actor="evaluator",
            freeze_proof=proof,
            evaluator_capability=capability_file.fileno(),
        )

    # Then the evaluator receives only the validated synthetic fixture.
    assert loaded["suite_id"] == "sdpa-final-v1"
    assert len(loaded["cases"]) == 128


def test_authorized_non_regular_descriptor_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given a valid capability but a pipe instead of a regular vault file.
    protocol = _protocol()
    proof = _freeze_proof("1")
    vault_bytes = canonical_bytes(synthetic_vault(protocol))
    capability_path = tmp_path / "evaluator.capability"
    _write_capability(protocol, capability_path, proof, _trusted_key(monkeypatch), vault_bytes)
    read_descriptor, write_descriptor = os.pipe()

    # When the authorized evaluator presents the pipe descriptor.
    try:
        with capability_path.open("rb") as capability_file:
            with pytest.raises(protocol.SuiteIntegrityError, match="^final suite integrity check failed$"):
                protocol.load_final_vault(
                    read_descriptor,
                    actor="evaluator",
                    freeze_proof=proof,
                    evaluator_capability=capability_file.fileno(),
                )
    finally:
        os.close(read_descriptor)
        os.close(write_descriptor)


def test_authorized_oversized_vault_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given a regular vault file one byte beyond the public read bound.
    protocol = _protocol()
    proof = _freeze_proof("1")
    vault_bytes = bytes(protocol._FINAL_VAULT_MAX_BYTES + 1)
    vault_path = tmp_path / "oversized.vault"
    vault_path.write_bytes(vault_bytes)
    capability_path = tmp_path / "evaluator.capability"
    _write_capability(protocol, capability_path, proof, _trusted_key(monkeypatch), vault_bytes)

    # When the authorized evaluator presents its descriptor.
    with vault_path.open("rb") as vault_file, capability_path.open("rb") as capability_file:
        # Then the bounded reader rejects it generically.
        with pytest.raises(protocol.SuiteIntegrityError, match="^final suite integrity check failed$"):
            protocol.load_final_vault(
                vault_file.fileno(),
                actor="evaluator",
                freeze_proof=proof,
                evaluator_capability=capability_file.fileno(),
            )


@pytest.mark.parametrize("failure", ["hash", "canonical", "schema"])
def test_external_vault_integrity_failures_are_generic(
    failure: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given external bytes with one integrity property broken.
    protocol = _protocol()
    proof = _freeze_proof("1")
    value = synthetic_vault(protocol)
    canonical = canonical_bytes(value)
    if failure == "hash":
        vault_bytes = canonical + b" "
        claimed_bytes = canonical
    elif failure == "canonical":
        vault_bytes = json_bytes = json.dumps(value).encode()
        claimed_bytes = json_bytes
    else:
        value["cases"] = value["cases"][:-1]
        vault_bytes = canonical_bytes(value)
        claimed_bytes = vault_bytes
    vault_path = tmp_path / "external.vault"
    vault_path.write_bytes(vault_bytes)
    capability_path = tmp_path / "evaluator.capability"
    _write_capability(protocol, capability_path, proof, _trusted_key(monkeypatch), claimed_bytes)

    # When the evaluator imports the malformed bytes.
    with vault_path.open("rb") as vault_file, capability_path.open("rb") as capability_file:
        # Then every integrity class fails without disclosing which field differed.
        with pytest.raises(protocol.SuiteIntegrityError, match="^final suite integrity check failed$"):
            protocol.load_final_vault(
                vault_file.fileno(),
                actor="evaluator",
                freeze_proof=proof,
                evaluator_capability=capability_file.fileno(),
            )
