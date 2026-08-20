from __future__ import annotations

import json
from pathlib import Path
from typing import NotRequired, TypeAlias, TypedDict

JsonScalar: TypeAlias = str | int | float | bool | None
MismatchValue: TypeAlias = JsonScalar | list[str]
JsonValue: TypeAlias = JsonScalar | list["JsonValue"] | dict[str, "JsonValue"]


class Artifact(TypedDict):
    path: str
    sha256: str
    size_bytes: int
    categories: list[str]


class Repository(TypedDict):
    id: str
    revision: str
    cache_prefix: str
    license: str
    license_declaration: NotRequired[str]
    artifacts: list[Artifact]


class ReleaseField(TypedDict):
    artifact: str
    format: str
    path: str
    expected: JsonScalar
    default: NotRequired[JsonScalar]


class ReleaseContract(TypedDict):
    effective_rwkv_variant: NotRequired[str]
    fields: list[ReleaseField]


class Manifest(TypedDict):
    schema_version: int
    repositories: list[Repository]
    release_contract: ReleaseContract
    static_code_inventory: list[dict[str, JsonScalar]]
    migration_map: list[dict[str, JsonScalar]]


class RevisionRecord(TypedDict):
    id: str
    revision: str


class ArtifactRecord(TypedDict):
    repository: str
    revision: str
    path: str
    categories: list[str]
    size_bytes: int
    sha256: str


class Report(TypedDict):
    verified: bool
    status: str
    deserialization_attempted: bool
    downloaded: list[str]
    repository_revisions: list[RevisionRecord]
    file_inventory: list[ArtifactRecord]
    static_code_inventory: list[dict[str, JsonScalar]]
    mismatches: list[dict[str, MismatchValue]]


class CachePathEscape(ValueError):
    pass


class ManifestSchemaError(ValueError):
    pass


def require_mapping(value: JsonValue, name: str) -> dict[str, JsonValue]:
    match value:
        case dict() as mapping:
            if not all(type(key) is str for key in mapping):
                raise ManifestSchemaError(f"{name} keys must be strings")
            return mapping
        case _:
            raise ManifestSchemaError(f"{name} must be an object")


def require_list(value: JsonValue, name: str) -> list[JsonValue]:
    match value:
        case list() as items:
            return items
        case _:
            raise ManifestSchemaError(f"{name} must be an array")


def require_string(value: JsonValue, name: str) -> str:
    if type(value) is not str or value == "":
        raise ManifestSchemaError(f"{name} must be a non-empty string")
    return value


def require_scalar(value: JsonValue, name: str) -> JsonScalar:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise ManifestSchemaError(f"{name} must be a scalar")


def require_scalar_mapping(value: JsonValue, name: str) -> dict[str, JsonScalar]:
    mapping = require_mapping(value, name)
    return {key: require_scalar(item, f"{name}.{key}") for key, item in mapping.items()}


def require_key(mapping: dict[str, JsonValue], key: str, name: str) -> JsonValue:
    if key not in mapping:
        raise ManifestSchemaError(f"{name}.{key} is required")
    return mapping[key]


def _require_repository(value: JsonValue, name: str) -> Repository:
    repository = require_mapping(value, name)
    artifacts = require_list(require_key(repository, "artifacts", name), f"{name}.artifacts")
    return {
        "id": require_string(require_key(repository, "id", name), f"{name}.id"),
        "revision": require_string(require_key(repository, "revision", name), f"{name}.revision"),
        "cache_prefix": require_string(require_key(repository, "cache_prefix", name), f"{name}.cache_prefix"),
        "license": require_string(require_key(repository, "license", name), f"{name}.license"),
        "license_declaration": repository["license_declaration"]
        if "license_declaration" in repository
        else None,
        "artifacts": [_require_artifact(item, f"{name}.artifacts[{index}]") for index, item in enumerate(artifacts)],
    }


def _require_artifact(value: JsonValue, name: str) -> Artifact:
    artifact = require_mapping(value, name)
    categories = require_list(require_key(artifact, "categories", name), f"{name}.categories")
    return {
        "path": require_string(require_key(artifact, "path", name), f"{name}.path"),
        "sha256": require_string(require_key(artifact, "sha256", name), f"{name}.sha256"),
        "size_bytes": require_key(artifact, "size_bytes", name)
        if type(require_key(artifact, "size_bytes", name)) is int
        else _raise_size_error(name),
        "categories": [require_string(category, f"{name}.categories[{index}]") for index, category in enumerate(categories)],
    }


def _raise_size_error(name: str) -> int:
    raise ManifestSchemaError(f"{name}.size_bytes must be an integer")


def _require_release_field(value: JsonValue, name: str) -> ReleaseField:
    field = require_mapping(value, name)
    release_field: ReleaseField = {
        "artifact": require_string(require_key(field, "artifact", name), f"{name}.artifact"),
        "format": require_string(require_key(field, "format", name), f"{name}.format"),
        "path": require_string(require_key(field, "path", name), f"{name}.path"),
        "expected": require_scalar(require_key(field, "expected", name), f"{name}.expected"),
    }
    if "default" in field:
        release_field["default"] = require_scalar(field["default"], f"{name}.default")
    return release_field


def _require_release_contract(value: JsonValue) -> ReleaseContract:
    contract = require_mapping(value, "release_contract")
    release_contract: ReleaseContract = {
        "fields": [
            _require_release_field(item, f"release_contract.fields[{index}]")
            for index, item in enumerate(require_list(require_key(contract, "fields", "release_contract"), "release_contract.fields"))
        ],
    }
    if "effective_rwkv_variant" in contract:
        release_contract["effective_rwkv_variant"] = require_string(
            contract["effective_rwkv_variant"], "release_contract.effective_rwkv_variant"
        )
    return release_contract


def validate_manifest(value: JsonValue) -> Manifest:
    root = require_mapping(value, "manifest")
    schema_version = require_key(root, "schema_version", "manifest")
    if type(schema_version) is not int or schema_version != 1:
        raise ManifestSchemaError("schema_version must be integer 1")
    manifest: Manifest = {
        "schema_version": schema_version,
        "repositories": [
            _require_repository(item, f"repositories[{index}]")
            for index, item in enumerate(require_list(require_key(root, "repositories", "manifest"), "repositories"))
        ],
        "release_contract": _require_release_contract(require_key(root, "release_contract", "manifest")),
        "static_code_inventory": [
            require_scalar_mapping(item, f"static_code_inventory[{index}]")
            for index, item in enumerate(require_list(require_key(root, "static_code_inventory", "manifest"), "static_code_inventory"))
        ],
        "migration_map": [
            require_scalar_mapping(item, f"migration_map[{index}]")
            for index, item in enumerate(require_list(require_key(root, "migration_map", "manifest"), "migration_map"))
        ],
    }
    return manifest


def failure_report(
    status: str,
    *,
    repositories: list[Repository] | None = None,
    inventory: list[ArtifactRecord] | None = None,
    static_code_inventory: list[dict[str, JsonScalar]] | None = None,
) -> Report:
    return {
        "verified": False,
        "status": status,
        "deserialization_attempted": False,
        "downloaded": [],
        "repository_revisions": [
            {"id": repository["id"], "revision": repository["revision"]}
            for repository in repositories or []
        ],
        "file_inventory": inventory or [],
        "static_code_inventory": static_code_inventory or [],
        "mismatches": [{"reason": status}],
    }


def yaml_scalars(path: Path) -> dict[str, JsonScalar]:
    values: dict[str, JsonScalar] = {}
    parents: list[tuple[int, str]] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        content = raw_line.split("#", maxsplit=1)[0].rstrip()
        if not content.strip() or ":" not in content:
            continue
        indent = len(content) - len(content.lstrip(" "))
        key, raw_value = content.strip().split(":", maxsplit=1)
        while parents and parents[-1][0] >= indent:
            parents.pop()
        dotted = ".".join([name for _, name in parents] + [key])
        text = raw_value.strip().strip("\"'")
        if not text:
            parents.append((indent, key))
            continue
        lowered = text.lower()
        if lowered in {"true", "false"}:
            values[dotted] = lowered == "true"
        elif lowered in {"null", "none", "~"}:
            values[dotted] = None
        else:
            try:
                values[dotted] = float(text) if any(mark in text for mark in ".eE") else int(text)
            except ValueError:
                values[dotted] = text
    return values


def nested_json(path: Path, dotted: str) -> JsonScalar:
    value = json.loads(path.read_text(encoding="utf-8"))
    for part in dotted.split("."):
        value = value[part]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise ValueError(f"release field is not scalar: {dotted}")
