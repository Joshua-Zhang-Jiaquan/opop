from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from typing import Final, TypeAlias, assert_never

from ._decode import JsonValue, Reader, parse_json
from ._decode_candidates import decode_candidate
from ._decode_evidence import decode_lineage, decode_measurement, decode_verification
from ._decode_execution import (
    decode_build,
    decode_execution_request,
    decode_execution_result,
    decode_package,
    decode_source,
)
from ._decode_fusion import decode_eager_plan, decode_fusion_metrics
from ._decode_manifests import decode_checkpoint, decode_environment, decode_suite
from ._decode_portfolios import decode_portfolio
from ._decode_regions import decode_region
from .candidates import KernelCandidate
from .enums import ContractKind
from .errors import MigrationRejectedError, SchemaMismatchError, UnsupportedVersionError
from .evidence import LineageManifest, Measurement, VerificationReport
from .execution import (
    BuildManifest,
    ExecutionRequest,
    ExecutionResult,
    PackageManifest,
    SourceManifest,
)
from .fusion import EagerPlanSpec, FusionMetrics
from .ids import ContentId
from .manifests import CheckpointManifest, EnvironmentManifest, SuiteManifest
from .portfolios import DispatchPortfolio
from .regions import SemanticRegion

SCHEMA: Final = "opop.gpu.contract"
VERSION: Final = 1

Contract: TypeAlias = (
    SemanticRegion
    | KernelCandidate
    | EnvironmentManifest
    | CheckpointManifest
    | SuiteManifest
    | VerificationReport
    | Measurement
    | LineageManifest
    | DispatchPortfolio
    | SourceManifest
    | BuildManifest
    | PackageManifest
    | ExecutionRequest
    | ExecutionResult
    | EagerPlanSpec
    | FusionMetrics
)


def _kind(contract: Contract) -> ContractKind:
    match contract:
        case SemanticRegion():
            return ContractKind.SEMANTIC_REGION
        case KernelCandidate():
            return ContractKind.KERNEL_CANDIDATE
        case EnvironmentManifest():
            return ContractKind.ENVIRONMENT_MANIFEST
        case CheckpointManifest():
            return ContractKind.CHECKPOINT_MANIFEST
        case SuiteManifest():
            return ContractKind.SUITE_MANIFEST
        case VerificationReport():
            return ContractKind.VERIFICATION_REPORT
        case Measurement():
            return ContractKind.MEASUREMENT
        case LineageManifest():
            return ContractKind.LINEAGE_MANIFEST
        case DispatchPortfolio():
            return ContractKind.DISPATCH_PORTFOLIO
        case SourceManifest():
            return ContractKind.SOURCE_MANIFEST
        case BuildManifest():
            return ContractKind.BUILD_MANIFEST
        case PackageManifest():
            return ContractKind.PACKAGE_MANIFEST
        case ExecutionRequest():
            return ContractKind.EXECUTION_REQUEST
        case ExecutionResult():
            return ContractKind.EXECUTION_RESULT
        case EagerPlanSpec():
            return ContractKind.EAGER_PLAN
        case FusionMetrics():
            return ContractKind.FUSION_METRICS
        case unreachable:
            assert_never(unreachable)


def canonical_json_bytes(contract: Contract) -> bytes:
    envelope = {
        "kind": _kind(contract),
        "payload": asdict(contract),
        "schema": SCHEMA,
        "version": VERSION,
    }
    encoded = json.dumps(
        envelope,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    )
    return encoded.encode("utf-8")


def encode_contract(contract: Contract) -> bytes:
    return canonical_json_bytes(contract)


def content_id(contract: Contract) -> ContentId:
    digest = hashlib.sha256(canonical_json_bytes(contract)).hexdigest()
    return ContentId(f"sha256:{digest}")


def _decode_payload(kind: ContractKind, value: JsonValue) -> Contract:
    match kind:
        case ContractKind.SEMANTIC_REGION:
            return decode_region(value)
        case ContractKind.KERNEL_CANDIDATE:
            return decode_candidate(value)
        case ContractKind.ENVIRONMENT_MANIFEST:
            return decode_environment(value)
        case ContractKind.CHECKPOINT_MANIFEST:
            return decode_checkpoint(value)
        case ContractKind.SUITE_MANIFEST:
            return decode_suite(value)
        case ContractKind.VERIFICATION_REPORT:
            return decode_verification(value)
        case ContractKind.MEASUREMENT:
            return decode_measurement(value)
        case ContractKind.LINEAGE_MANIFEST:
            return decode_lineage(value)
        case ContractKind.DISPATCH_PORTFOLIO:
            return decode_portfolio(value)
        case ContractKind.SOURCE_MANIFEST:
            return decode_source(value)
        case ContractKind.BUILD_MANIFEST:
            return decode_build(value)
        case ContractKind.PACKAGE_MANIFEST:
            return decode_package(value)
        case ContractKind.EXECUTION_REQUEST:
            return decode_execution_request(value)
        case ContractKind.EXECUTION_RESULT:
            return decode_execution_result(value)
        case ContractKind.EAGER_PLAN:
            return decode_eager_plan(value)
        case ContractKind.FUSION_METRICS:
            return decode_fusion_metrics(value)
        case unreachable:
            assert_never(unreachable)


def _envelope(document: str | bytes) -> Reader:
    return Reader.exact(parse_json(document), "$", ("kind", "payload", "schema", "version"))


def decode_contract(document: str | bytes) -> Contract:
    envelope = _envelope(document)
    schema = envelope.string("schema")
    if schema != SCHEMA:
        raise SchemaMismatchError(SCHEMA, schema)
    version = envelope.integer("version")
    if version != VERSION:
        raise UnsupportedVersionError(SCHEMA, version, (VERSION,))
    return _decode_payload(envelope.enum("kind", ContractKind), envelope.value("payload"))


def reject_migration(document: str | bytes, target_version: int) -> None:
    envelope = _envelope(document)
    raise MigrationRejectedError(envelope.integer("version"), target_version)
