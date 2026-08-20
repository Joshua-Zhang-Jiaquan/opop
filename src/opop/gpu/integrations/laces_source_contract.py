from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Final


TRUSTED_SOURCE_CONTRACT_SHA256: Final = "4d34f378c623f194dec2e143a014b1ce3dd9d22772c046799017aa5dc6556e35"
SOURCE_REPOSITORY: Final = "SII-Jiaquan/StateDiffRWKV-2.9B-trajectory4096-pretrained"
SOURCE_REVISION: Final = "2c1d07678f833f5525c8f8d225a5199bdc028bbf"
BACKBONE_REPOSITORY: Final = "RWKV/RWKV7-Goose-World3-2.9B-HF"
BACKBONE_REVISION: Final = "b742a96904c69424901f2b8cf729b67863168063"


@dataclass(frozen=True, slots=True)
class SourceContractError(Exception):
    detail: str

    def __str__(self) -> str:
        return f"trusted LACES source contract rejected: {self.detail}"


@dataclass(frozen=True, slots=True)
class SourceAsset:
    repository: str
    revision: str
    path: str
    sha256: str
    size_bytes: int


@dataclass(frozen=True, slots=True)
class TrustedSourceContract:
    digest: str
    schema_version: int
    assets: dict[tuple[str, str], SourceAsset]


_REQUIRED_SOURCE_PATHS: Final = {
    "source_checkpoint": (SOURCE_REPOSITORY, "model.pt", "opaque_checkpoint"),
    "backbone_weights": (BACKBONE_REPOSITORY, "model.safetensors", "safetensors"),
    "backbone_config": (BACKBONE_REPOSITORY, "config.json", "json"),
    "generation_config": (BACKBONE_REPOSITORY, "generation_config.json", "json"),
    "model_code": (BACKBONE_REPOSITORY, "modeling_rwkv7.py", "python"),
    "runtime_code": (BACKBONE_REPOSITORY, "__init__.py", "python"),
    "tokenizer_code": (BACKBONE_REPOSITORY, "hf_rwkv_tokenizer.py", "python"),
    "tokenizer_vocab": (BACKBONE_REPOSITORY, "rwkv_vocab_v20230424.txt", "text"),
    "tokenizer_config": (BACKBONE_REPOSITORY, "tokenizer_config.json", "json"),
    "special_tokens": (BACKBONE_REPOSITORY, "special_tokens_map.json", "json"),
    "source_card_license": (SOURCE_REPOSITORY, "README.md", "text"),
    "backbone_card_license": (BACKBONE_REPOSITORY, "README.md", "text"),
    "auxiliary_stats": (SOURCE_REPOSITORY, "release_metadata.json", "json"),
}


def _exact_mapping(value: object, keys: frozenset[str], name: str) -> dict[str, object]:
    if not isinstance(value, dict) or set(value) != keys:
        raise SourceContractError(f"{name} fields are not exact")
    return value


def _string(value: object, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise SourceContractError(f"{name} must be a non-empty string")
    return value


def _integer(value: object, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise SourceContractError(f"{name} must be a nonnegative integer")
    return value


def _artifact(repository: str, revision: str, value: object, name: str) -> SourceAsset:
    artifact = _exact_mapping(value, frozenset({"categories", "path", "sha256", "size_bytes"}), name)
    categories = artifact["categories"]
    if not isinstance(categories, list) or not categories or not all(isinstance(category, str) and category for category in categories):
        raise SourceContractError(f"{name}.categories are invalid")
    digest = _string(artifact["sha256"], f"{name}.sha256")
    if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
        raise SourceContractError(f"{name}.sha256 is invalid")
    return SourceAsset(repository, revision, _string(artifact["path"], f"{name}.path"), digest, _integer(artifact["size_bytes"], f"{name}.size_bytes"))


def parse_trusted_source_contract(raw: bytes, *, expected_digest: str = TRUSTED_SOURCE_CONTRACT_SHA256) -> TrustedSourceContract:
    digest = hashlib.sha256(raw).hexdigest()
    if digest != expected_digest:
        raise SourceContractError("canonical source-contract digest mismatch")
    try:
        root = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise SourceContractError("source contract is invalid JSON") from error
    manifest = _exact_mapping(root, frozenset({"migration_map", "purpose", "release_contract", "repositories", "schema_version", "static_code_inventory"}), "source contract")
    if manifest["schema_version"] != 1:
        raise SourceContractError("source contract schema version mismatch")
    repositories = manifest["repositories"]
    if not isinstance(repositories, list) or len(repositories) != 2:
        raise SourceContractError("source contract repositories are invalid")
    assets: dict[tuple[str, str], SourceAsset] = {}
    identities = ((SOURCE_REPOSITORY, SOURCE_REVISION), (BACKBONE_REPOSITORY, BACKBONE_REVISION))
    for index, expected in enumerate(identities):
        repository = _exact_mapping(repositories[index], frozenset({"artifacts", "cache_prefix", "id", "license", "license_declaration", "revision"}), f"repositories[{index}]")
        identity = (_string(repository["id"], f"repositories[{index}].id"), _string(repository["revision"], f"repositories[{index}].revision"))
        if identity != expected:
            raise SourceContractError("source contract pinned repository identity mismatch")
        records = repository["artifacts"]
        if not isinstance(records, list) or not records:
            raise SourceContractError("source contract artifact inventory is invalid")
        for artifact_index, record in enumerate(records):
            asset = _artifact(*identity, record, f"repositories[{index}].artifacts[{artifact_index}]")
            key = (asset.repository, asset.path)
            if key in assets:
                raise SourceContractError("source contract artifact path is duplicated")
            assets[key] = asset
    contract = TrustedSourceContract(digest, 1, assets)
    required_source_assets(contract)
    return contract


def load_trusted_source_contract(path: Path) -> TrustedSourceContract:
    return parse_trusted_source_contract(path.read_bytes())


def required_source_assets(contract: TrustedSourceContract) -> dict[str, tuple[SourceAsset, str]]:
    records: dict[str, tuple[SourceAsset, str]] = {}
    for role, (repository, path, asset_type) in _REQUIRED_SOURCE_PATHS.items():
        asset = contract.assets.get((repository, path))
        if asset is None:
            raise SourceContractError(f"source contract required role is absent: {role}")
        records[role] = (asset, asset_type)
    return records
