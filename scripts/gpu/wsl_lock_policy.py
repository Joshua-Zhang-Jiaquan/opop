from __future__ import annotations

import importlib.metadata
import importlib.util
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Final, TypeAlias

JsonValue: TypeAlias = str | int | float | bool | None | list["JsonValue"] | dict[str, "JsonValue"]

CANONICAL_LOCK_SHA256: Final = "f8f353ef2189e287955720fc21dde03da26ae672f2894a0f09025d63567be548"
TOP_KEYS: Final = {"schema_version", "compatibility", "components", "artifacts", "policy"}
COMPATIBILITY_KEYS: Final = {"cxx11_abi", "cuda", "device_sm", "platform", "python", "torch"}
COMPONENT_KEYS: Final = {
    "bubblewrap",
    "compute_sanitizer",
    "cuda_toolkit",
    "cutlass_cute",
    "flash_attention",
    "triton",
}
POLICY_KEYS: Final = {
    "allowed_backend_states",
    "automatic_install",
    "compatibility_failure",
    "environment",
    "external_artifacts",
    "host_windows_python_mutation",
}
ARTIFACT_KEYS: Final = {
    "torch": {"filename", "sha256", "url"},
    "triton": {"filename", "sha256", "url"},
    "flash_attention": {"commit", "filename", "sha256", "url"},
    "cutlass": {"filename", "sha256", "url"},
    "bubblewrap": {"build", "filename", "sha256", "url"},
}


class LockSchemaError(Exception):
    pass


@dataclass(frozen=True, slots=True)
class PackagePolicy:
    module: str
    distribution: str
    version_source: str
    artifact: str


PACKAGE_POLICIES: Final = (
    PackagePolicy("torch", "torch", "torch", "torch"),
    PackagePolicy("triton", "triton", "triton", "triton"),
    PackagePolicy("flash_attn", "flash-attn", "flash_attention", "flash_attention"),
)


def require_mapping(value: JsonValue, name: str) -> dict[str, JsonValue]:
    match value:
        case dict() as mapping:
            if not all(isinstance(key, str) for key in mapping):
                raise LockSchemaError(f"{name} keys must be strings")
            return mapping
        case _:
            raise LockSchemaError(f"{name} must be an object")


def require_keys(mapping: dict[str, JsonValue], expected: set[str], name: str) -> None:
    if set(mapping) != expected:
        raise LockSchemaError(f"{name} keys differ from required schema")


def validate_lock(value: JsonValue) -> dict[str, JsonValue]:
    root = require_mapping(value, "lock")
    require_keys(root, TOP_KEYS, "lock")
    if type(root["schema_version"]) is not int or root["schema_version"] != 1:
        raise LockSchemaError("schema_version must be integer 1")
    compatibility = require_mapping(root["compatibility"], "compatibility")
    require_keys(compatibility, COMPATIBILITY_KEYS, "compatibility")
    if type(compatibility["cxx11_abi"]) is not bool or type(compatibility["device_sm"]) is not int:
        raise LockSchemaError("compatibility ABI and device fields have invalid types")
    version_keys = COMPATIBILITY_KEYS - {"cxx11_abi", "device_sm"}
    if not all(type(compatibility[key]) is str for key in version_keys):
        raise LockSchemaError("compatibility version fields must be strings")
    components = require_mapping(root["components"], "components")
    require_keys(components, COMPONENT_KEYS, "components")
    if not all(type(component) is str and component for component in components.values()):
        raise LockSchemaError("component versions must be non-empty strings")
    artifacts = require_mapping(root["artifacts"], "artifacts")
    require_keys(artifacts, set(ARTIFACT_KEYS), "artifacts")
    for artifact_name, expected_keys in ARTIFACT_KEYS.items():
        artifact = require_mapping(artifacts[artifact_name], f"artifacts.{artifact_name}")
        require_keys(artifact, expected_keys, f"artifacts.{artifact_name}")
        if not all(type(field) is str and field for field in artifact.values()):
            raise LockSchemaError(f"artifacts.{artifact_name} fields must be non-empty strings")
        digest = artifact["sha256"]
        if not isinstance(digest, str) or len(digest) != 64:
            raise LockSchemaError(f"artifacts.{artifact_name}.sha256 is invalid")
        if any(character not in "0123456789abcdef" for character in digest):
            raise LockSchemaError(f"artifacts.{artifact_name}.sha256 is invalid")
        url = artifact["url"]
        if not isinstance(url, str) or not url.startswith("https://"):
            raise LockSchemaError(f"artifacts.{artifact_name}.url must use HTTPS")
    policy = require_mapping(root["policy"], "policy")
    require_keys(policy, POLICY_KEYS, "policy")
    if policy["allowed_backend_states"] != ["execute", "emit_only", "unavailable"]:
        raise LockSchemaError("policy.allowed_backend_states is invalid")
    boolean_keys = {"automatic_install", "host_windows_python_mutation"}
    if not all(type(policy[key]) is bool for key in boolean_keys):
        raise LockSchemaError("policy mutation fields must be booleans")
    text_keys = POLICY_KEYS - boolean_keys - {"allowed_backend_states"}
    if not all(type(policy[key]) is str and policy[key] for key in text_keys):
        raise LockSchemaError("policy text fields must be non-empty strings")
    return root


def package_provenance(
    policy: PackagePolicy,
    artifact: dict[str, JsonValue],
    expected_version: str,
) -> dict[str, JsonValue]:
    record: dict[str, JsonValue] = {
        "distribution": policy.distribution,
        "expected_version": expected_version,
        "artifact_sha256": artifact["sha256"],
        "artifact_url": artifact["url"],
        "installed_version": None,
        "module_origin": None,
        "direct_url": None,
        "direct_url_sha256": None,
        "provenance_verified": False,
    }
    try:
        distribution = importlib.metadata.distribution(policy.distribution)
    except importlib.metadata.PackageNotFoundError:
        return record
    record["installed_version"] = distribution.version
    direct_url_text = distribution.read_text("direct_url.json")
    try:
        direct_url = json.loads(direct_url_text) if direct_url_text else None
    except json.JSONDecodeError:
        return record
    if not isinstance(direct_url, dict):
        return record
    archive_info = direct_url.get("archive_info")
    if not isinstance(archive_info, dict):
        return record
    hash_value = archive_info.get("hash")
    hashes = archive_info.get("hashes")
    direct_digest = hashes.get("sha256") if isinstance(hashes, dict) else None
    if isinstance(hash_value, str) and hash_value.startswith("sha256="):
        direct_digest = hash_value.removeprefix("sha256=")
    direct_url_value = direct_url.get("url")
    record["direct_url"] = direct_url_value if isinstance(direct_url_value, str) else None
    record["direct_url_sha256"] = direct_digest if isinstance(direct_digest, str) else None
    spec = importlib.util.find_spec(policy.module)
    origin = Path(spec.origin).resolve() if spec is not None and spec.origin else None
    record["module_origin"] = str(origin) if origin is not None else None
    distribution_files = distribution.files or ()
    owns_origin = origin is not None and any(
        Path(str(distribution.locate_file(file))).resolve() == origin for file in distribution_files
    )
    record["provenance_verified"] = bool(
        distribution.version == expected_version
        and record["direct_url"] == artifact["url"]
        and record["direct_url_sha256"] == artifact["sha256"]
        and owns_origin
    )
    return record
