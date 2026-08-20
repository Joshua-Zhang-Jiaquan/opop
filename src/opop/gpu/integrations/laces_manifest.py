from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Final

import torch
from safetensors.torch import save

from .laces_provenance import (
    VENDOR_BYTES_BLOCKER,
    DoneClaim,
    ReleaseKind,
    parse_release_kind,
    source_manifest_digest,
    synthetic_fixture_identity,
)
from .laces_source_contract import (
    TrustedSourceContract,
    load_trusted_source_contract,
    required_source_assets,
)

FORMAT: Final = "opop.laces.sealed"
VERSION: Final = 3
JsonScalar = int | str | float | bool | None


@dataclass(frozen=True, slots=True)
class CheckpointSealError(Exception):
    detail: str

    def __str__(self) -> str:
        return f"sealed LACES checkpoint rejected: {self.detail}"


@dataclass(frozen=True, slots=True)
class ManifestSchemaError(CheckpointSealError):
    pass


@dataclass(frozen=True, slots=True)
class ValidatedManifest:
    config: dict[str, JsonScalar]
    tokenizer_bytes: bytes
    done_claim: DoneClaim


def canonical_json_bytes(value: Mapping[str, object]) -> bytes:
    return json.dumps(value, allow_nan=False, ensure_ascii=True, separators=(",", ":"), sort_keys=True).encode()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def safe_child(root: Path, relative: str) -> Path:
    parsed = PurePosixPath(relative)
    if parsed.is_absolute() or ".." in parsed.parts or "\\" in relative or ":" in relative:
        raise ManifestSchemaError(f"unsafe sealed artifact path: {relative}")
    candidate = root.joinpath(*parsed.parts).resolve(strict=False)
    if not candidate.is_relative_to(root.resolve()):
        raise ManifestSchemaError(f"sealed artifact escapes package: {relative}")
    return candidate


def tensor_records(tensors: Mapping[str, torch.Tensor]) -> list[dict[str, object]]:
    return [
        {"dtype": str(tensor.dtype).removeprefix("torch."), "name": name, "shape": list(tensor.shape), "sha256": sha256_bytes(save({name: tensor}))}
        for name, tensor in sorted(tensors.items())
    ]


def _exact(value: object, keys: frozenset[str], name: str) -> dict[str, object]:
    if not isinstance(value, dict) or set(value) != keys:
        raise ManifestSchemaError(f"{name} fields are not exact")
    return value


def _string(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise ManifestSchemaError(f"{name} must be a string")
    return value


def _integer(value: object, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ManifestSchemaError(f"{name} must be an integer")
    return value


def _asset(root: Path, value: object, name: str, *, normalized: bool = False) -> tuple[bytes, dict[str, JsonScalar]]:
    asset = _exact(value, frozenset({"normalized", "path", "sha256", "size_bytes"}) if normalized else frozenset({"contract", "path", "sha256", "size_bytes"}), name)
    path = safe_child(root, _string(asset["path"], f"{name} path"))
    if not path.is_file():
        raise ManifestSchemaError(f"{name} asset is absent")
    bytes_value = path.read_bytes()
    if _integer(asset["size_bytes"], f"{name} size") != len(bytes_value) or _string(asset["sha256"], f"{name} digest") != sha256_bytes(bytes_value):
        raise ManifestSchemaError(f"{name} asset digest mismatch")
    try:
        parsed = json.loads(bytes_value)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ManifestSchemaError(f"{name} asset is invalid JSON") from error
    if not isinstance(parsed, dict) or bytes_value != canonical_json_bytes(parsed):
        raise ManifestSchemaError(f"{name} asset must be canonical JSON")
    scalar_map = {key: item for key, item in parsed.items() if isinstance(key, str) and isinstance(item, (int, str, float, bool, type(None)))}
    if len(scalar_map) != len(parsed):
        raise ManifestSchemaError(f"{name} asset must be a scalar JSON object")
    if normalized and asset["normalized"] != scalar_map:
        raise ManifestSchemaError("config normalized values mismatch")
    if not normalized and asset["contract"] != "token_to_int_json":
        raise ManifestSchemaError("tokenizer contract mismatch")
    return bytes_value, scalar_map


def _source(manifest: dict[str, object]) -> tuple[str, dict[str, int | str]]:
    source = _exact(manifest["source_checkpoint"], frozenset({"path", "repository", "revision", "sha256", "size_bytes"}), "source checkpoint")
    source_values: dict[str, int | str] = {"path": _string(source["path"], "source path"), "repository": _string(source["repository"], "source repository"), "revision": _string(source["revision"], "source revision"), "sha256": _string(source["sha256"], "source digest"), "size_bytes": _integer(source["size_bytes"], "source size")}
    source_manifest = _exact(manifest["source_manifest"], frozenset({"digest", "schema", "version"}), "source-manifest")
    if source_manifest["schema"] != "opop.laces.source-manifest" or source_manifest["version"] != 1:
        raise ManifestSchemaError("source-manifest schema mismatch")
    digest = _string(source_manifest["digest"], "source-manifest digest")
    if digest != source_manifest_digest(source_values):
        raise ManifestSchemaError("source-manifest digest mismatch")
    return digest, source_values


def _file_asset(root: Path, value: object, name: str) -> None:
    asset = _exact(value, frozenset({"path", "sha256", "size_bytes"}), name)
    path = safe_child(root, _string(asset["path"], f"{name} path"))
    if not path.is_file():
        raise ManifestSchemaError(f"{name} asset is absent")
    if _integer(asset["size_bytes"], f"{name} size") != path.stat().st_size:
        raise ManifestSchemaError(f"{name} asset size mismatch")
    if _string(asset["sha256"], f"{name} digest") != sha256_file(path):
        raise ManifestSchemaError(f"{name} asset digest mismatch")


def _pinned_vendor(root: Path, manifest: dict[str, object], code_hashes: Mapping[str, str], contract: TrustedSourceContract) -> None:
    vendor = _exact(manifest["vendor"], frozenset({"assets", "status", "upstream"}), "vendor provenance")
    upstream = _exact(vendor["upstream"], frozenset({"repository", "revision"}), "vendor upstream")
    if vendor["status"] != VENDOR_BYTES_BLOCKER:
        raise ManifestSchemaError("vendor provenance status mismatch")
    if not _string(upstream["repository"], "vendor repository") or not _string(upstream["revision"], "vendor revision"):
        raise ManifestSchemaError("vendor upstream identity is incomplete")
    expected = required_source_assets(contract)
    local_roles = {
        "conversion_code": "laces_conversion.py",
        "sealer_code": "seal_laces_checkpoint.py",
        "checkpoint_code": "laces_checkpoint.py",
        "manifest_code": "laces_manifest.py",
        "provenance_code": "laces_provenance.py",
        "publication_code": "laces_publication.py",
        "sandbox_profile_code": "laces_sandbox_profile.py",
        "reference_code": "rwkv7.py",
        "migration_map": "migration-map.json",
    }
    assets = manifest["pinned_assets"]
    if not isinstance(assets, list) or len(assets) != len(expected) + len(local_roles):
        raise ManifestSchemaError("pinned asset role inventory is incomplete")
    seen_roles: set[str] = set()
    seen_paths: set[str] = set()
    for index, value in enumerate(assets):
        asset = _exact(value, frozenset({"path", "provenance", "role", "sha256", "size_bytes", "type"}), f"pinned asset[{index}]")
        role = _string(asset["role"], f"pinned asset[{index}].role")
        path = _string(asset["path"], f"pinned asset[{index}].path")
        if role in seen_roles or path in seen_paths:
            raise ManifestSchemaError("pinned asset role or path is duplicated")
        seen_roles.add(role)
        seen_paths.add(path)
        _file_asset(root, {"path": path, "sha256": asset["sha256"], "size_bytes": asset["size_bytes"]}, f"pinned {role}")
        if role in expected:
            source_asset, asset_type = expected[role]
            provenance = _exact(asset["provenance"], frozenset({"repository", "revision", "source"}), f"pinned {role} provenance")
            if asset["type"] != asset_type or provenance != {"repository": source_asset.repository, "revision": source_asset.revision, "source": "trusted_source_contract"} or asset["sha256"] != source_asset.sha256 or asset["size_bytes"] != source_asset.size_bytes:
                raise ManifestSchemaError(f"pinned {role} contract mismatch")
        elif role in local_roles:
            provenance = _exact(asset["provenance"], frozenset({"source"}), f"pinned {role} provenance")
            if asset["type"] != "local_code" or provenance != {"source": "audited_local_code"}:
                raise ManifestSchemaError(f"pinned {role} provenance mismatch")
            if role == "migration_map":
                if path != "migration-map.json":
                    raise ManifestSchemaError("pinned migration_map path mismatch")
            elif asset["sha256"] != code_hashes[local_roles[role]]:
                raise ManifestSchemaError(f"pinned {role} digest mismatch")
        else:
            raise ManifestSchemaError("pinned asset role is unknown")
    if seen_roles != set(expected) | set(local_roles):
        raise ManifestSchemaError("pinned asset role inventory is incomplete")
    runtime = _exact(manifest["runtime_identities"], frozenset({"pytorch", "safetensors"}), "runtime identities")
    if runtime != {"pytorch": torch.__version__, "safetensors": __import__("safetensors").__version__}:
        raise ManifestSchemaError("runtime identities mismatch")
    if manifest["expected_auxiliary_schema"] != {"release_metadata": "opaque_vendor_json", "migration_map": "canonical_json"}:
        raise ManifestSchemaError("expected auxiliary schema mismatch")


def _default_source_contract() -> TrustedSourceContract:
    return load_trusted_source_contract(Path(__file__).parents[3] / "gpu-env" / "laces-4096-source.json")


def validate_manifest(root: Path, tensors: Mapping[str, torch.Tensor], code_hashes: Mapping[str, str], *, source_contract: TrustedSourceContract | None = None) -> ValidatedManifest:
    try:
        raw = safe_child(root, "manifest.json").read_bytes()
        parsed = json.loads(raw)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ManifestSchemaError(f"manifest unavailable or invalid: {error}") from None
    if not isinstance(parsed, dict) or raw != canonical_json_bytes(parsed):
        raise ManifestSchemaError("manifest must be a canonical JSON object")
    common = frozenset({"code_hashes", "config", "conversion", "format", "migration", "profile", "release_kind", "runtime", "schema", "sealer", "source_checkpoint", "source_manifest", "tensor_hashes", "tensor_keys", "tokenizer", "version", "weights"})
    try:
        kind: ReleaseKind = parse_release_kind(_string(parsed.get("release_kind"), "release_kind"))
    except ValueError:
        raise ManifestSchemaError("release_kind must be synthetic_fixture or pinned_release") from None
    match kind:
        case "synthetic_fixture":
            manifest = _exact(parsed, common | {"synthetic_fixture"}, "synthetic manifest")
        case "pinned_release":
            manifest = _exact(parsed, common | {"expected_auxiliary_schema", "pinned_assets", "runtime_identities", "source_contract", "vendor"}, "pinned manifest")
    if manifest["format"] != FORMAT or manifest["version"] != VERSION:
        raise ManifestSchemaError("schema format or version mismatch")
    source_digest, source_checkpoint = _source(manifest)
    runtime = _exact(manifest["runtime"], frozenset({"device", "pytorch", "pytorch_git_version", "safe_globals", "safe_globals_sha256", "weights_only"}), "runtime")
    if runtime["device"] != "cpu" or runtime["pytorch"] != torch.__version__ or runtime["pytorch_git_version"] != str(torch.version.git_version) or runtime["weights_only"] is not True or runtime["safe_globals"] != [] or runtime["safe_globals_sha256"] != sha256_bytes(canonical_json_bytes({"safe_globals": []})):
        raise ManifestSchemaError("safe-global runtime contract mismatch")
    sealer = _exact(manifest["sealer"], frozenset({"module"}), "sealer")
    if sealer["module"] != "opop.gpu.integrations.laces_checkpoint" or manifest["code_hashes"] != dict(code_hashes):
        raise ManifestSchemaError("audited local implementation hash mismatch")
    conversion = _exact(manifest["conversion"], frozenset({"module", "sha256", "weights_only"}), "conversion")
    if conversion["module"] != "opop.gpu.integrations.laces_conversion" or conversion["sha256"] != code_hashes["laces_conversion.py"] or conversion["weights_only"] is not True:
        raise ManifestSchemaError("conversion identity mismatch")
    migration = _exact(manifest["migration"], frozenset({"expected_schema", "mapping"}), "migration")
    expected = migration["expected_schema"]
    if migration["mapping"] != {"latent_dit.": "latent_denoiser.", "trajectory_dit.": "trajectory_denoiser."} or not isinstance(expected, list) or expected != tensor_records(tensors):
        raise ManifestSchemaError("migration expected schema mismatch")
    weights = _exact(manifest["weights"], frozenset({"path", "sha256", "size_bytes", "tensors"}), "weights")
    weights_path = safe_child(root, _string(weights["path"], "weights path"))
    if not weights_path.is_file() or _string(weights["sha256"], "weights digest") != sha256_file(weights_path) or _integer(weights["size_bytes"], "weights size") != weights_path.stat().st_size:
        raise ManifestSchemaError("weights artifact digest mismatch")
    records = weights["tensors"]
    expected_records = tensor_records(tensors)
    expected_hashes = {record["name"]: record["sha256"] for record in expected_records}
    if not isinstance(records, list) or records != expected_records or manifest["tensor_hashes"] != expected_hashes or manifest["tensor_keys"] != sorted(tensors) or manifest["schema"] != sorted(tensors) or len({record["name"] for record in records if isinstance(record, dict) and isinstance(record.get("name"), str)}) != len(records):
        raise ManifestSchemaError("per-tensor provenance mismatch")
    config_bytes, config = _asset(root, manifest["config"], "config", normalized=True)
    tokenizer_bytes, tokenizer = _asset(root, manifest["tokenizer"], "tokenizer")
    if not all(isinstance(value, int) and not isinstance(value, bool) for value in tokenizer.values()):
        raise ManifestSchemaError("tokenizer contract must be token-to-int data")
    profile = _exact(manifest["profile"], frozenset({"name", "pickle", "remote_code"}), "profile")
    if profile != {"name": "cpu_weights_only", "pickle": False, "remote_code": False}:
        raise ManifestSchemaError("runtime profile mismatch")
    match kind:
        case "synthetic_fixture":
            fixture = _exact(manifest["synthetic_fixture"], frozenset({"identity", "kind"}), "synthetic fixture")
            identity = _string(fixture["identity"], "synthetic fixture identity")
            if fixture["kind"] != "synthetic_fixture" or identity != synthetic_fixture_identity(config, source_checkpoint, expected_records, {key: value for key, value in tokenizer.items() if isinstance(value, int) and not isinstance(value, bool)}):
                raise ManifestSchemaError("synthetic fixture identity mismatch")
            claim = DoneClaim(kind, source_digest, identity)
        case "pinned_release":
            contract = source_contract or _default_source_contract()
            source_contract_record = _exact(manifest["source_contract"], frozenset({"digest", "schema", "version"}), "trusted source contract")
            if source_contract_record != {"digest": contract.digest, "schema": "opop.laces.trusted-source-contract", "version": contract.schema_version}:
                raise ManifestSchemaError("trusted source-contract identity mismatch")
            expected_source, _ = required_source_assets(contract)["source_checkpoint"]
            if source_checkpoint != {"path": expected_source.path, "repository": expected_source.repository, "revision": expected_source.revision, "sha256": expected_source.sha256, "size_bytes": expected_source.size_bytes}:
                raise ManifestSchemaError("source checkpoint does not match trusted source contract")
            _pinned_vendor(root, manifest, code_hashes, contract)
            claim = DoneClaim(kind, contract.digest, VENDOR_BYTES_BLOCKER)
        case unreachable:
            raise AssertionError(unreachable)
    return ValidatedManifest(config, tokenizer_bytes, claim)
