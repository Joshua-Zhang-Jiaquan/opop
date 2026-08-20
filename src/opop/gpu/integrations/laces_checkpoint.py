from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Final

import torch
from safetensors.torch import load_file

from .laces_manifest import (
    CheckpointSealError,
    JsonScalar,
    ManifestSchemaError,
    canonical_json_bytes,
    safe_child,
    sha256_bytes,
    sha256_file,
    validate_manifest,
)
from .laces_provenance import PINNED_RELEASE_KIND, VENDOR_BYTES_BLOCKER, DoneClaim

_CODE_FILES: Final = (
    "laces_checkpoint.py",
    "laces_conversion.py",
    "laces_manifest.py",
    "laces_provenance.py",
    "laces_source_contract.py",
    "rwkv7.py",
)


@dataclass(frozen=True, slots=True)
class SealedLacesCheckpoint:
    config: dict[str, JsonScalar]
    tokenizer_bytes: bytes
    tensors: dict[str, torch.Tensor]
    release_kind: str
    done_claim: DoneClaim


def _code_hashes() -> dict[str, str]:
    root = Path(__file__).parent
    paths = {name: root / name for name in _CODE_FILES[:-1]}
    paths["rwkv7.py"] = root.parent / "reference" / "rwkv7.py"
    paths["seal_laces_checkpoint.py"] = root.parents[3] / "scripts" / "gpu" / "seal_laces_checkpoint.py"
    paths["laces_publication.py"] = root / "laces_publication.py"
    paths["laces_sandbox_profile.py"] = root / "laces_sandbox_profile.py"
    paths["laces-4096-source.json"] = root.parents[3] / "gpu-env" / "laces-4096-source.json"
    return {name: sha256_file(path) for name, path in paths.items()}


def _canonical(document: Mapping[str, object]) -> bytes:
    return canonical_json_bytes(document)


def _sha256(path: Path) -> str:
    return sha256_file(path)


def _sha256_bytes(value: bytes) -> str:
    return sha256_bytes(value)


def _safe_child(root: Path, relative: str) -> Path:
    return safe_child(root, relative)


def _tensor_hashes(tensors: dict[str, torch.Tensor]) -> dict[str, str]:
    from .laces_manifest import tensor_records

    return {record["name"]: record["sha256"] for record in tensor_records(tensors) if isinstance(record["name"], str) and isinstance(record["sha256"], str)}


def load_sealed_checkpoint(directory: Path, *, expected_manifest_sha256: str) -> SealedLacesCheckpoint:
    root = directory.resolve()
    try:
        manifest_path = safe_child(root, "manifest.json")
        if sha256_file(manifest_path) != expected_manifest_sha256:
            raise ManifestSchemaError("trusted seal manifest digest mismatch")
        document = json.loads(manifest_path.read_bytes())
        if not isinstance(document, dict):
            raise ManifestSchemaError("manifest must be a JSON object")
        weights_name = document["weights"]["path"]
        if not isinstance(weights_name, str):
            raise ManifestSchemaError("weights path must be a string")
        tensors = load_file(str(safe_child(root, weights_name)), device="cpu")
        validated = validate_manifest(root, tensors, _code_hashes())
    except ManifestSchemaError:
        raise
    except (OSError, TypeError, ValueError, KeyError) as error:
        raise ManifestSchemaError(f"manifest unavailable or invalid: {error}") from None
    if validated.done_claim.release_kind == PINNED_RELEASE_KIND:
        raise CheckpointSealError(VENDOR_BYTES_BLOCKER)
    return SealedLacesCheckpoint(validated.config, validated.tokenizer_bytes, tensors, validated.done_claim.release_kind, validated.done_claim)
