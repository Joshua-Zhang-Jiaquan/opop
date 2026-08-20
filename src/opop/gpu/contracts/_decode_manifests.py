from __future__ import annotations

from ._decode import JsonValue, Reader
from .enums import CapabilityMode, SuitePhase
from .ids import CheckpointId, ContentId, EnvironmentId, RegionId, SuiteCaseId, SuiteId
from .manifests import (
    Capability,
    CheckpointManifest,
    EnvironmentManifest,
    FileDigest,
    PackageVersion,
    SuiteCase,
    SuiteManifest,
)


def _package(value: JsonValue, path: str) -> PackageVersion:
    reader = Reader.exact(value, path, ("name", "version", "content_id"))
    content = reader.optional_string("content_id")
    return PackageVersion(reader.string("name"), reader.string("version"), None if content is None else ContentId(content))


def _capability(value: JsonValue, path: str) -> Capability:
    reader = Reader.exact(value, path, ("name", "mode"))
    return Capability(reader.string("name"), reader.enum("mode", CapabilityMode))


def decode_environment(value: JsonValue) -> EnvironmentManifest:
    reader = Reader.exact(
        value,
        "$.payload",
        ("id", "python_version", "platform", "target_sm", "driver_version", "cuda_version", "packages", "capabilities"),
    )
    packages = tuple(_package(item, f"$.payload.packages[{index}]") for index, item in enumerate(reader.array("packages")))
    capabilities = tuple(_capability(item, f"$.payload.capabilities[{index}]") for index, item in enumerate(reader.array("capabilities")))
    return EnvironmentManifest(
        EnvironmentId(reader.string("id")),
        reader.string("python_version"),
        reader.string("platform"),
        reader.integer("target_sm"),
        reader.string("driver_version"),
        reader.string("cuda_version"),
        packages,
        capabilities,
    )


def _file_digest(value: JsonValue, path: str) -> FileDigest:
    reader = Reader.exact(value, path, ("path", "size_bytes", "content_id"))
    return FileDigest(reader.string("path"), reader.integer("size_bytes"), ContentId(reader.string("content_id")))


def decode_checkpoint(value: JsonValue) -> CheckpointManifest:
    reader = Reader.exact(value, "$.payload", ("id", "repository", "revision", "files", "config_id", "code_id"))
    files = tuple(_file_digest(item, f"$.payload.files[{index}]") for index, item in enumerate(reader.array("files")))
    return CheckpointManifest(
        CheckpointId(reader.string("id")),
        reader.string("repository"),
        reader.string("revision"),
        files,
        ContentId(reader.string("config_id")),
        ContentId(reader.string("code_id")),
    )


def _suite_case(value: JsonValue, path: str) -> SuiteCase:
    reader = Reader.exact(value, path, ("id", "region_id", "seed"))
    return SuiteCase(SuiteCaseId(reader.string("id")), RegionId(reader.string("region_id")), reader.integer("seed"))


def decode_suite(value: JsonValue) -> SuiteManifest:
    reader = Reader.exact(value, "$.payload", ("id", "phase", "protocol_id", "cases"))
    cases = tuple(_suite_case(item, f"$.payload.cases[{index}]") for index, item in enumerate(reader.array("cases")))
    return SuiteManifest(
        SuiteId(reader.string("id")),
        reader.enum("phase", SuitePhase),
        ContentId(reader.string("protocol_id")),
        cases,
    )
