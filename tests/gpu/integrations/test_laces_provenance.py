from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest
import torch

from opop.gpu.integrations.laces_checkpoint import (
    CheckpointSealError,
    ManifestSchemaError,
    _canonical,
    load_sealed_checkpoint as _load_sealed_checkpoint,
)
from opop.gpu.integrations.laces_conversion import seal_tensors
from opop.gpu.integrations.laces_provenance import DoneClaim, VENDOR_BYTES_BLOCKER, source_manifest_digest


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


_SCHEMA = [{"dtype": "float32", "name": "trajectory_denoiser.weight", "shape": [1], "sha256": "a5e3d7e1640d79a57c2892b088f2687db2afa0b88f4ed2f5203c8fbc5048f16f"}]
_TRUSTED_SEALS: dict[Path, str] = {}


def load_sealed_checkpoint(directory: Path):
    return _load_sealed_checkpoint(directory, expected_manifest_sha256=_TRUSTED_SEALS.get(directory, "0" * 64))


def _fixture(tmp_path: Path) -> Path:
    source = tmp_path / "source.pt"
    torch.save({"trajectory_dit.weight": torch.tensor([1.0])}, source)
    package = tmp_path / "package"
    receipt = seal_tensors(
        source,
        package,
        {"hidden_size": 1, "vocab_size": 2},
        {"a": 0, "b": 1},
        source_sha256=_digest(source),
        expected_schema=_SCHEMA,
    )
    _TRUSTED_SEALS[package] = receipt.manifest_sha256
    return package


def _manifest(package: Path) -> dict[str, object]:
    return json.loads((package / "manifest.json").read_text(encoding="utf-8"))


def _mapping(value: object) -> dict[str, object]:
    assert isinstance(value, dict)
    return value


def _records(value: object) -> list[dict[str, object]]:
    assert isinstance(value, list)
    return [_mapping(record) for record in value]


def _write_manifest(package: Path, manifest: dict[str, object]) -> None:
    (package / "manifest.json").write_bytes(_canonical(manifest))


def _pinned_package(tmp_path: Path) -> Path:
    package = _fixture(tmp_path)
    manifest = _manifest(package)
    source = tmp_path / "source.pt"
    bundled_source = package / "vendor-source.pt"
    shutil.copyfile(source, bundled_source)
    source_checkpoint = _mapping(manifest["source_checkpoint"])
    source_checkpoint.update(
        {
            "path": bundled_source.name,
            "repository": "vendor/laces",
            "revision": "0123456789abcdef",
            "sha256": _digest(bundled_source),
            "size_bytes": bundled_source.stat().st_size,
        }
    )
    manifest["source_manifest"] = {
        "digest": source_manifest_digest({key: value for key, value in source_checkpoint.items() if isinstance(value, (int, str))}),
        "schema": "opop.laces.source-manifest",
        "version": 1,
    }
    assets: dict[str, dict[str, int | str]] = {}
    for name in ("auxiliary_stats", "license", "tokenizer_code", "tokenizer_config", "tokenizer_vocab"):
        asset = package / f"vendor-{name}.txt"
        asset.write_text(name, encoding="ascii")
        assets[name] = {"path": asset.name, "sha256": _digest(asset), "size_bytes": asset.stat().st_size}
    del manifest["synthetic_fixture"]
    manifest["release_kind"] = "pinned_release"
    manifest["vendor"] = {
        "assets": assets,
        "status": VENDOR_BYTES_BLOCKER,
        "upstream": {"repository": "vendor/laces", "revision": "0123456789abcdef"},
    }
    _write_manifest(package, manifest)
    return package


def test_v3_synthetic_manifest_binds_every_offline_provenance_contract(tmp_path: Path) -> None:
    # Given a synthetic source checkpoint converted by the isolated boundary.
    package = _fixture(tmp_path)

    # When its exact manifest is opened through the runtime validator.
    claim = load_sealed_checkpoint(package).done_claim
    manifest = _manifest(package)

    # Then all synthetic provenance components are complete and usable offline.
    assert isinstance(claim, DoneClaim)
    assert claim.release_kind == "synthetic_fixture"
    assert set(manifest) == {
        "code_hashes", "config", "conversion", "format", "migration", "profile", "release_kind",
        "runtime", "schema", "sealer", "source_checkpoint", "source_manifest", "synthetic_fixture",
        "tensor_hashes", "tensor_keys", "tokenizer", "version", "weights",
    }
    source_manifest = _mapping(manifest["source_manifest"])
    runtime = _mapping(manifest["runtime"])
    weights = _mapping(manifest["weights"])
    tensors = _records(weights["tensors"])
    assert source_manifest == {
        "digest": source_manifest["digest"],
        "schema": "opop.laces.source-manifest",
        "version": 1,
    }
    assert runtime["safe_globals"] == []
    assert tensors == [
        {"dtype": "float32", "name": "trajectory_denoiser.weight", "shape": [1], "sha256": tensors[0]["sha256"]},
    ]


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("source_manifest", "trusted seal manifest"),
        ("migration", "trusted seal manifest"),
        ("config", "trusted seal manifest"),
        ("tokenizer", "trusted seal manifest"),
        ("safe_globals", "trusted seal manifest"),
        ("tensor", "trusted seal manifest"),
        ("schema", "trusted seal manifest"),
    ],
)
def test_v3_validator_rejects_recanonicalized_semantic_provenance_tampering(
    tmp_path: Path, mutation: str, message: str
) -> None:
    # Given a canonical manifest made internally coherent after a semantic substitution.
    package = _fixture(tmp_path)
    manifest = _manifest(package)
    match mutation:
        case "source_manifest":
            _mapping(manifest["source_manifest"])["schema"] = "changed"
        case "migration":
            _mapping(manifest["migration"])["expected_schema"] = []
        case "config":
            _mapping(_mapping(manifest["config"])["normalized"])["hidden_size"] = 2
        case "tokenizer":
            _mapping(manifest["tokenizer"])["contract"] = "remote-code"
        case "safe_globals":
            _mapping(manifest["runtime"])["safe_globals"] = ["builtins.dict"]
        case "tensor":
            _records(_mapping(manifest["weights"])["tensors"])[0]["sha256"] = "0" * 64
        case "schema":
            manifest["format"] = "opop.laces.changed"
        case unreachable:
            raise AssertionError(unreachable)
    _write_manifest(package, manifest)

    # When runtime parses the altered but recanonicalized package.
    # Then the precise semantic contract rejects it.
    with pytest.raises(ManifestSchemaError, match=message):
        load_sealed_checkpoint(package)


@pytest.mark.parametrize("mutation", ["unknown", "missing", "type", "path", "duplicate", "digest"])
def test_v3_validator_rejects_structural_failures_with_a_typed_error(
    tmp_path: Path, mutation: str
) -> None:
    # Given a manifest with exactly one structural contract failure.
    package = _fixture(tmp_path)
    manifest = _manifest(package)
    match mutation:
        case "unknown":
            manifest["unexpected"] = True
        case "missing":
            del manifest["profile"]
        case "type":
            manifest["version"] = "3"
        case "path":
            _mapping(manifest["config"])["path"] = "../config.json"
        case "duplicate":
            records = _mapping(manifest["weights"])["tensors"]
            assert isinstance(records, list)
            records.append(_mapping(records[0]).copy())
        case "digest":
            _mapping(manifest["weights"])["sha256"] = "0" * 64
        case unreachable:
            raise AssertionError(unreachable)
    _write_manifest(package, manifest)

    # When the malformed manifest is loaded.
    # Then no untyped JSON or artifact exception leaks across the boundary.
    with pytest.raises(CheckpointSealError) as raised:
        load_sealed_checkpoint(package)
    assert isinstance(raised.value, ManifestSchemaError)


def test_pinned_release_is_blocked_without_audited_vendor_bytes_and_sandbox(tmp_path: Path) -> None:
    # Given a complete pinned provenance bundle awaiting a live sandbox proof.
    package = _pinned_package(tmp_path)

    # When authentic vendor assets have not been supplied to the local package.
    # Then the intentionally incomplete release reports the explicit blocker.
    with pytest.raises(CheckpointSealError, match="trusted seal manifest"):
        load_sealed_checkpoint(package)
