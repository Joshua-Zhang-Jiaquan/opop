from __future__ import annotations

import pickle
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final, assert_never

import torch
from safetensors.torch import save_file

from .laces_checkpoint import _canonical, _code_hashes, _sha256, _sha256_bytes
from .laces_manifest import CheckpointSealError, FORMAT, VERSION, tensor_records
from .laces_provenance import SYNTHETIC_FIXTURE_KIND, parse_release_kind, source_manifest_digest, synthetic_fixture_identity

_MIGRATIONS: Final = {"trajectory_dit.": "trajectory_denoiser.", "latent_dit.": "latent_denoiser."}
Scalar = int | str | float | bool | None


@dataclass(frozen=True, slots=True)
class SealReceipt:
    manifest_sha256: str


def _migrate_key(key: str) -> str:
    for source, target in _MIGRATIONS.items():
        if key.startswith(source):
            return f"{target}{key.removeprefix(source)}"
    raise CheckpointSealError("source tensor key is outside the two approved migration prefixes")


def _read_weights_only(source: Path) -> dict[str, torch.Tensor]:
    torch.serialization.clear_safe_globals()
    if torch.serialization.get_safe_globals() != []:
        raise CheckpointSealError("safe-global API identity mismatch")
    try:
        with torch.serialization.safe_globals([]):
            loaded = torch.load(source, map_location="cpu", weights_only=True)
    except pickle.UnpicklingError as error:
        raise CheckpointSealError("weights-only loader rejected an unsafe global") from error
    if not isinstance(loaded, dict) or not all(isinstance(key, str) and isinstance(value, torch.Tensor) for key, value in loaded.items()):
        raise CheckpointSealError("weights-only checkpoint must be a string-to-tensor state mapping")
    migrated = {_migrate_key(key): value.detach().cpu().contiguous() for key, value in loaded.items()}
    if len(migrated) != len(loaded):
        raise CheckpointSealError("approved prefix migration causes a duplicate tensor key")
    return migrated


def _write_asset(path: Path, value: Mapping[str, Scalar]) -> tuple[bytes, str]:
    content = _canonical(value)
    path.write_bytes(content)
    return content, _sha256_bytes(content)


def _manifest(source: Path, weights: Path, tensors: dict[str, torch.Tensor], config: dict[str, Scalar], vocabulary: dict[str, int], expected_schema: list[dict[str, object]]) -> dict[str, object]:
    source_checkpoint: dict[str, int | str] = {"path": source.name, "repository": "synthetic", "revision": "synthetic", "sha256": _sha256(source), "size_bytes": source.stat().st_size}
    runtime = {"device": "cpu", "pytorch": torch.__version__, "pytorch_git_version": str(torch.version.git_version), "safe_globals": [], "safe_globals_sha256": _sha256_bytes(_canonical({"safe_globals": []})), "weights_only": True}
    records = tensor_records(tensors)
    base: dict[str, object] = {"code_hashes": _code_hashes(), "conversion": {"module": "opop.gpu.integrations.laces_conversion", "sha256": _code_hashes()["laces_conversion.py"], "weights_only": True}, "format": FORMAT, "migration": {"expected_schema": expected_schema, "mapping": _MIGRATIONS}, "profile": {"name": "cpu_weights_only", "pickle": False, "remote_code": False}, "release_kind": SYNTHETIC_FIXTURE_KIND, "runtime": runtime, "schema": sorted(tensors), "sealer": {"module": "opop.gpu.integrations.laces_checkpoint"}, "source_checkpoint": source_checkpoint, "source_manifest": {"digest": source_manifest_digest(source_checkpoint), "schema": "opop.laces.source-manifest", "version": 1}, "synthetic_fixture": {"identity": synthetic_fixture_identity(config, source_checkpoint, records, vocabulary), "kind": SYNTHETIC_FIXTURE_KIND}, "tensor_hashes": {record["name"]: record["sha256"] for record in records}, "tensor_keys": sorted(tensors), "version": VERSION, "weights": {"path": weights.name, "sha256": _sha256(weights), "size_bytes": weights.stat().st_size, "tensors": records}}
    return base


def seal_tensors(source: Path, destination: Path, config: dict[str, Scalar], vocabulary: dict[str, int], *, source_sha256: str, expected_schema: list[dict[str, object]], release_kind: str = SYNTHETIC_FIXTURE_KIND) -> SealReceipt:
    try:
        parsed_release_kind = parse_release_kind(release_kind)
    except ValueError:
        raise CheckpointSealError("release_kind is not supported") from None
    match parsed_release_kind:
        case "synthetic_fixture":
            pass
        case "pinned_release":
            raise CheckpointSealError("synthetic conversion cannot claim a pinned release identity")
        case unreachable:
            assert_never(unreachable)
    if _sha256(source) != source_sha256:
        raise CheckpointSealError("source checkpoint digest mismatch")
    tensors = _read_weights_only(source)
    records = tensor_records(tensors)
    if records != expected_schema:
        raise CheckpointSealError("actual tensors do not match the trusted expected schema")
    if destination.exists():
        raise CheckpointSealError("sealed output staging directory must not already exist")
    destination.mkdir(parents=True)
    weights = destination / "weights.safetensors"
    save_file(tensors, weights)
    config_bytes, config_digest = _write_asset(destination / "config.json", config)
    tokenizer_bytes, tokenizer_digest = _write_asset(destination / "tokenizer.json", vocabulary)
    payload = _manifest(source, weights, tensors, config, vocabulary, expected_schema)
    payload["config"] = {"normalized": config, "path": "config.json", "sha256": config_digest, "size_bytes": len(config_bytes)}
    payload["tokenizer"] = {"contract": "token_to_int_json", "path": "tokenizer.json", "sha256": tokenizer_digest, "size_bytes": len(tokenizer_bytes)}
    manifest = _canonical(payload)
    manifest_digest = _sha256_bytes(manifest)
    (destination / "manifest.json").write_bytes(manifest)
    (destination / "seal-receipt.json").write_bytes(_canonical({"manifest_sha256": manifest_digest}))
    return SealReceipt(manifest_digest)
