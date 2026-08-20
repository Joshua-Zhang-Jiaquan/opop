from __future__ import annotations

from ._decode import JsonValue, Reader
from ._decode_candidates import _named_int
from ._decode_manifests import _file_digest
from .enums import Backend
from .execution import (
    BuildManifest,
    Entrypoint,
    ExecutionRequest,
    ExecutionResult,
    PackageManifest,
    RuntimeArtifact,
    SourceManifest,
)
from .ids import ContentId, EnvironmentId, RequestId
from .manifests import FileDigest
from .tiers import ClaimScope, EvidenceTier, IsolationTier, PerformanceClaimClass


def _entrypoint(value: JsonValue, path: str) -> Entrypoint:
    reader = Reader.exact(value, path, ("name", "symbol", "backend"))
    return Entrypoint(reader.string("name"), reader.string("symbol"), reader.enum("backend", Backend))


def _entrypoints(reader: Reader, name: str, path: str) -> tuple[Entrypoint, ...]:
    return tuple(_entrypoint(item, f"{path}.{name}[{index}]") for index, item in enumerate(reader.array(name)))


def _file_digests(reader: Reader, name: str, path: str) -> tuple[FileDigest, ...]:
    return tuple(_file_digest(item, f"{path}.{name}[{index}]") for index, item in enumerate(reader.array(name)))


def decode_source(value: JsonValue) -> SourceManifest:
    reader = Reader.exact(value, "$.payload", ("files", "entrypoints", "lineage_id"))
    return SourceManifest(
        _file_digests(reader, "files", "$.payload"),
        _entrypoints(reader, "entrypoints", "$.payload"),
        ContentId(reader.string("lineage_id")),
    )


def decode_build(value: JsonValue) -> BuildManifest:
    reader = Reader.exact(value, "$.payload", ("backend", "target_sm", "source_id", "binary_id", "environment_id"))
    return BuildManifest(
        reader.enum("backend", Backend),
        reader.integer("target_sm"),
        ContentId(reader.string("source_id")),
        ContentId(reader.string("binary_id")),
        EnvironmentId(reader.string("environment_id")),
    )


def _runtime(value: JsonValue, path: str) -> RuntimeArtifact:
    reader = Reader.exact(value, path, ("environment_id", "isolation", "timeout_seconds"))
    return RuntimeArtifact(
        EnvironmentId(reader.string("environment_id")),
        reader.enum("isolation", IsolationTier),
        reader.integer("timeout_seconds"),
    )


def decode_package(value: JsonValue) -> PackageManifest:
    reader = Reader.exact(value, "$.payload", ("members", "entrypoints", "source_id", "build_id"))
    return PackageManifest(
        _file_digests(reader, "members", "$.payload"),
        _entrypoints(reader, "entrypoints", "$.payload"),
        ContentId(reader.string("source_id")),
        ContentId(reader.string("build_id")),
    )


def decode_execution_request(value: JsonValue) -> ExecutionRequest:
    reader = Reader.exact(value, "$.payload", ("id", "package_id", "entrypoint", "arguments", "runtime", "tier"))
    arguments = tuple(
        _named_int(item, f"$.payload.arguments[{index}]") for index, item in enumerate(reader.array("arguments"))
    )
    return ExecutionRequest(
        RequestId(reader.string("id")),
        ContentId(reader.string("package_id")),
        reader.string("entrypoint"),
        arguments,
        _runtime(reader.value("runtime"), "$.payload.runtime"),
        reader.enum("tier", EvidenceTier),
    )


def decode_execution_result(value: JsonValue) -> ExecutionResult:
    reader = Reader.exact(
        value,
        "$.payload",
        ("request_id", "request_content_id", "tier", "claim_scope", "performance_claim", "outputs"),
    )
    return ExecutionResult(
        RequestId(reader.string("request_id")),
        ContentId(reader.string("request_content_id")),
        reader.enum("tier", EvidenceTier),
        reader.enum("claim_scope", ClaimScope),
        reader.enum("performance_claim", PerformanceClaimClass),
        _file_digests(reader, "outputs", "$.payload"),
    )
