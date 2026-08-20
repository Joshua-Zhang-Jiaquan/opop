from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import torch

from opop.gpu.integrations.laces_checkpoint import _code_hashes
from opop.gpu.integrations.laces_conversion import seal_tensors
from opop.gpu.integrations.laces_manifest import ManifestSchemaError, canonical_json_bytes, sha256_file, validate_manifest
from opop.gpu.integrations.laces_provenance import source_manifest_digest
from opop.gpu.integrations.laces_source_contract import (
    BACKBONE_REPOSITORY,
    BACKBONE_REVISION,
    SOURCE_REPOSITORY,
    SOURCE_REVISION,
    TRUSTED_SOURCE_CONTRACT_SHA256,
    parse_trusted_source_contract,
    required_source_assets,
)


_SCHEMA = [{"dtype": "float32", "name": "trajectory_denoiser.weight", "shape": [1], "sha256": "a5e3d7e1640d79a57c2892b088f2687db2afa0b88f4ed2f5203c8fbc5048f16f"}]
_LOCAL_ROLES = {
    "conversion_code": "laces_conversion.py",
    "sealer_code": "seal_laces_checkpoint.py",
    "checkpoint_code": "laces_checkpoint.py",
    "manifest_code": "laces_manifest.py",
    "provenance_code": "laces_provenance.py",
    "publication_code": "laces_publication.py",
    "sandbox_profile_code": "laces_sandbox_profile.py",
    "reference_code": "rwkv7.py",
}


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fixture_contract(package: Path) -> tuple[bytes, object]:
    root = Path(__file__).parents[3]
    source = json.loads((root / "gpu-env" / "laces-4096-source.json").read_text(encoding="utf-8"))
    for repository in source["repositories"]:
        for artifact in repository["artifacts"]:
            original_path = artifact["path"]
            content = f"synthetic-test-fixture:{repository['id']}:{original_path}".encode()
            artifact["sha256"] = hashlib.sha256(content).hexdigest()
            artifact["size_bytes"] = len(content)
    raw = json.dumps(source, ensure_ascii=True, separators=(",", ":"), sort_keys=True).encode()
    return raw, parse_trusted_source_contract(raw, expected_digest=hashlib.sha256(raw).hexdigest())


def _pinned_fixture(tmp_path: Path) -> tuple[Path, object, dict[str, torch.Tensor]]:
    source = tmp_path / "synthetic-source.pt"
    torch.save({"trajectory_dit.weight": torch.tensor([1.0])}, source)
    package = tmp_path / "package"
    seal_tensors(source, package, {"hidden_size": 1}, {"a": 0}, source_sha256=_digest(source), expected_schema=_SCHEMA)
    _, contract = _fixture_contract(package)
    document = json.loads((package / "manifest.json").read_text(encoding="utf-8"))
    code_hashes = _code_hashes()
    records = required_source_assets(contract)
    source_asset, _ = records["source_checkpoint"]
    for role, (asset, _) in records.items():
        target = package / (asset.path if role == "source_checkpoint" else f"roles/{role}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(f"synthetic-test-fixture:{asset.repository}:{asset.path}".encode())
    document["release_kind"] = "pinned_release"
    document.pop("synthetic_fixture")
    document["source_checkpoint"] = {"path": source_asset.path, "repository": source_asset.repository, "revision": source_asset.revision, "sha256": source_asset.sha256, "size_bytes": source_asset.size_bytes}
    document["source_manifest"] = {"digest": source_manifest_digest(document["source_checkpoint"]), "schema": "opop.laces.source-manifest", "version": 1}
    document["source_contract"] = {"digest": contract.digest, "schema": "opop.laces.trusted-source-contract", "version": 1}
    document["vendor"] = {"assets": {}, "status": "awaiting_audited_vendor_bytes_and_sandbox", "upstream": {"repository": BACKBONE_REPOSITORY, "revision": BACKBONE_REVISION}}
    document["runtime_identities"] = {"pytorch": torch.__version__, "safetensors": __import__("safetensors").__version__}
    document["expected_auxiliary_schema"] = {"release_metadata": "opaque_vendor_json", "migration_map": "canonical_json"}
    pinned_assets: list[dict[str, object]] = []
    for role, (asset, asset_type) in records.items():
        path = asset.path if role == "source_checkpoint" else f"roles/{role}"
        pinned_assets.append({"role": role, "path": path, "sha256": asset.sha256, "size_bytes": asset.size_bytes, "type": asset_type, "provenance": {"repository": asset.repository, "revision": asset.revision, "source": "trusted_source_contract"}})
    integration = Path(__file__).parents[3] / "src" / "opop" / "gpu" / "integrations"
    for role, filename in _LOCAL_ROLES.items():
        origin = integration / filename
        if filename == "seal_laces_checkpoint.py":
            origin = Path(__file__).parents[3] / "scripts" / "gpu" / filename
        elif filename == "rwkv7.py":
            origin = integration.parent / "reference" / filename
        target = package / f"audited/{filename}"
        target.parent.mkdir(exist_ok=True)
        target.write_bytes(origin.read_bytes())
        pinned_assets.append({"role": role, "path": target.relative_to(package).as_posix(), "sha256": sha256_file(target), "size_bytes": target.stat().st_size, "type": "local_code", "provenance": {"source": "audited_local_code"}})
    migration = package / "migration-map.json"
    migration.write_bytes(canonical_json_bytes({"latent_dit.": "latent_denoiser.", "trajectory_dit.": "trajectory_denoiser."}))
    pinned_assets.append({"role": "migration_map", "path": migration.name, "sha256": sha256_file(migration), "size_bytes": migration.stat().st_size, "type": "local_code", "provenance": {"source": "audited_local_code"}})
    document["pinned_assets"] = pinned_assets
    document["code_hashes"] = code_hashes
    (package / "manifest.json").write_bytes(canonical_json_bytes(document))
    return package, contract, {"trajectory_denoiser.weight": torch.tensor([1.0])}


def test_actual_source_contract_digest_and_identity_are_pinned() -> None:
    # Given the repository's checked-in pinned source contract.
    raw = (Path(__file__).parents[3] / "gpu-env" / "laces-4096-source.json").read_bytes()

    # When the strict trusted parser reads it with its fixed digest.
    contract = parse_trusted_source_contract(raw)

    # Then its actual file digest and source/backbone identities are exact.
    assert hashlib.sha256(raw).hexdigest() == TRUSTED_SOURCE_CONTRACT_SHA256
    source, _ = required_source_assets(contract)["source_checkpoint"]
    assert (source.repository, source.revision) == (SOURCE_REPOSITORY, SOURCE_REVISION)


def test_pinned_complete_synthetic_structure_reaches_only_vendor_blocker(tmp_path: Path) -> None:
    # Given a complete synthetic test fixture whose asset roles mirror the pinned contract.
    package, contract, tensors = _pinned_fixture(tmp_path)

    # When strict structure and all fixture digests are validated.
    validated = validate_manifest(package, tensors, _code_hashes(), source_contract=contract)

    # Then it reaches the explicit external blocker without claiming authentic bytes.
    assert validated.done_claim.fixture_identity == "awaiting_audited_vendor_bytes_and_sandbox"


@pytest.mark.parametrize("failure", ["missing", "tampered"])
def test_pinned_role_failure_rejects_before_vendor_blocker(tmp_path: Path, failure: str) -> None:
    # Given every required pinned role represented by synthetic test-fixture bytes.
    package, contract, tensors = _pinned_fixture(tmp_path)
    document = json.loads((package / "manifest.json").read_text(encoding="utf-8"))

    # When each role is respectively absent or digest-tampered.
    for asset in document["pinned_assets"]:
        target = package / asset["path"]
        original = target.read_bytes()
        match failure:
            case "missing":
                target.unlink()
            case "tampered":
                target.write_bytes(b"synthetic-test-fixture-tampered")
            case unreachable:
                raise AssertionError(unreachable)
        with pytest.raises(ManifestSchemaError, match=f"pinned {asset['role']} asset"):
            validate_manifest(package, tensors, _code_hashes(), source_contract=contract)
        match failure:
            case "missing":
                target.write_bytes(original)
            case "tampered":
                target.write_bytes(original)
            case unreachable:
                raise AssertionError(unreachable)
