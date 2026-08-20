from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Final

from opop.gpu.artifacts import ArtifactId, CacheKey, CampaignId, canonical_json_bytes, sha256_id
from opop.gpu.artifacts.codec import JsonValue

from .analytical import DEFAULT_AVAILABLE_VRAM_BYTES
from .domain import ALLOWED_SEEDS, Architecture, CandidateParameters, Fidelity, GpuSearchError, OperationFamily, ProposalId, SearchBudget, SearchSuite
from .mutation import RegisteredRewrite, RewriteKind, RewriteMode
from .surrogate import AblationMode, AcquisitionKind, AcquisitionParameters

_VERSION: Final = 2
_HASH_PREFIX: Final = "sha256:"
_CONTEXT_SCHEMA: Final = "opop.gpu.search.identity.context"
_CACHE_SCHEMA: Final = "opop.gpu.search.identity.cache"
_CAMPAIGN_SCHEMA: Final = "opop.gpu.search.identity.campaign"
_CANDIDATE_SCHEMA: Final = "opop.gpu.search.identity.candidate"
_SCHEDULE_SCHEMA: Final = "opop.gpu.search.identity.schedule"
_PROPOSAL_SCHEMA: Final = "opop.gpu.search.identity.proposal"


def _hash(value: str) -> ArtifactId:
    if len(value) != 71 or not value.startswith(_HASH_PREFIX) or any(item not in "0123456789abcdef" for item in value[7:]):
        raise GpuSearchError("identity requires a SHA-256 artifact ID")
    return ArtifactId(value)


def _document(encoded: bytes, schema: str) -> dict[str, JsonValue]:
    try:
        value: JsonValue = json.loads(encoded)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise GpuSearchError("identity codec received malformed JSON") from error
    if not isinstance(value, dict) or value.get("schema") != schema or value.get("version") != _VERSION:
        raise GpuSearchError("identity codec schema mismatch")
    return value


def _text(value: JsonValue, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise GpuSearchError(f"identity {field} must be nonblank text")
    return value


def _integer(value: JsonValue, field: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise GpuSearchError(f"identity {field} must be an integer")
    return value


def _number(value: JsonValue, field: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise GpuSearchError(f"identity {field} must be numeric")
    return float(value)


def _list(value: JsonValue, field: str) -> list[JsonValue]:
    if not isinstance(value, list):
        raise GpuSearchError(f"identity {field} must be a list")
    return value


@dataclass(frozen=True, slots=True)
class SearchContext:
    policy_id: ArtifactId
    semantic_id: ArtifactId
    environment_id: ArtifactId
    compiler_id: ArtifactId
    backend_id: ArtifactId
    input_id: ArtifactId
    suite_id: ArtifactId
    method_id: ArtifactId

    def __post_init__(self) -> None:
        values = tuple(_hash(str(value)) for value in self.artifact_ids)
        if len(set(values)) != len(values):
            raise GpuSearchError("search context artifact IDs must be unique")

    @property
    def artifact_ids(self) -> tuple[ArtifactId, ...]:
        return (self.policy_id, self.semantic_id, self.environment_id, self.compiler_id, self.backend_id, self.input_id, self.suite_id, self.method_id)

    @classmethod
    def artifact_fields(cls) -> tuple[str, ...]:
        return ("policy_id", "semantic_id", "environment_id", "compiler_id", "backend_id", "input_id", "suite_id", "method_id")

    def encode(self) -> bytes:
        return search_context_bytes(self)


def search_context_bytes(context: SearchContext) -> bytes:
    return bytes(canonical_json_bytes({"artifact_ids": list(context.artifact_ids), "schema": _CONTEXT_SCHEMA, "version": _VERSION}))


def decode_search_context(encoded: bytes) -> SearchContext:
    value = _document(encoded, _CONTEXT_SCHEMA)
    if set(value) != {"artifact_ids", "schema", "version"} or not isinstance(value["artifact_ids"], list) or len(value["artifact_ids"]) != 8:
        raise GpuSearchError("search context codec fields are invalid")
    identifiers = tuple(_hash(_text(item, "artifact ID")) for item in value["artifact_ids"])
    context = SearchContext(*identifiers)
    if search_context_bytes(context) != encoded:
        raise GpuSearchError("search context bytes are not canonical")
    return context


def candidate_id(candidate: CandidateParameters) -> ArtifactId:
    return sha256_id(canonical_json_bytes({"schema": _CANDIDATE_SCHEMA, "tile_m": candidate.tile_m, "tile_n": candidate.tile_n, "version": _VERSION, "stages": candidate.stages}))


def schedule_id(candidate: CandidateParameters) -> ArtifactId:
    return sha256_id(canonical_json_bytes({"schema": _SCHEDULE_SCHEMA, "tile_m": candidate.tile_m, "tile_n": candidate.tile_n, "version": _VERSION, "stages": candidate.stages}))


canonical_candidate_id = candidate_id
canonical_schedule_id = schedule_id


@dataclass(frozen=True, slots=True)
class SearchCacheIdentity:
    context: SearchContext
    seed: int
    operation_family: OperationFamily
    architecture: Architecture
    suite: SearchSuite
    schedule_id: ArtifactId
    candidate_id: ArtifactId
    fidelity: Fidelity

    def __post_init__(self) -> None:
        _search_scope(self.seed, self.suite)
        _hash(str(self.schedule_id))
        _hash(str(self.candidate_id))

    @property
    def cache_key(self) -> CacheKey:
        return CacheKey(sha256_id(search_cache_identity_bytes(self)))

    def encode(self) -> bytes:
        return search_cache_identity_bytes(self)


def _search_scope(seed: int, suite: SearchSuite) -> None:
    if seed not in ALLOWED_SEEDS:
        raise GpuSearchError("identity seed is not sealed")
    if suite is not SearchSuite.TUNING:
        raise GpuSearchError("held-out suite is inaccessible to search identity")


def search_cache_identity_bytes(identity: SearchCacheIdentity) -> bytes:
    context = _document(search_context_bytes(identity.context), _CONTEXT_SCHEMA)
    return bytes(canonical_json_bytes({"architecture": identity.architecture.value, "candidate_id": identity.candidate_id, "context": context, "fidelity": identity.fidelity.value, "operation_family": identity.operation_family.value, "schedule_id": identity.schedule_id, "schema": _CACHE_SCHEMA, "seed": identity.seed, "suite": identity.suite.value, "version": _VERSION}))


def decode_search_cache_identity(encoded: bytes) -> SearchCacheIdentity:
    value = _document(encoded, _CACHE_SCHEMA)
    required = {"architecture", "candidate_id", "context", "fidelity", "operation_family", "schedule_id", "schema", "seed", "suite", "version"}
    if set(value) != required or not isinstance(value["context"], dict):
        raise GpuSearchError("search cache identity codec fields are invalid")
    context = decode_search_context(canonical_json_bytes(value["context"]))
    try:
        identity = SearchCacheIdentity(context, _integer(value["seed"], "seed"), OperationFamily(_text(value["operation_family"], "operation family")), Architecture(_text(value["architecture"], "architecture")), SearchSuite(_text(value["suite"], "suite")), _hash(_text(value["schedule_id"], "schedule ID")), _hash(_text(value["candidate_id"], "candidate ID")), Fidelity(_text(value["fidelity"], "fidelity")))
    except ValueError as error:
        raise GpuSearchError("search cache identity enum is invalid") from error
    if search_cache_identity_bytes(identity) != encoded:
        raise GpuSearchError("search cache identity bytes are not canonical")
    return identity


@dataclass(frozen=True, slots=True)
class CampaignContext:
    context: SearchContext
    seed: int
    operation_family: OperationFamily
    architecture: Architecture
    suite: SearchSuite
    budget: SearchBudget
    acquisition: AcquisitionParameters
    rewrites: tuple[RegisteredRewrite, ...]
    roots: tuple[CandidateParameters, ...]
    available_vram_bytes: int = DEFAULT_AVAILABLE_VRAM_BYTES

    def __post_init__(self) -> None:
        _search_scope(self.seed, self.suite)
        if self.available_vram_bytes < 0:
            raise GpuSearchError("campaign available VRAM must be nonnegative")
        roots = tuple(
            CandidateParameters(str(candidate_id(item)), item.tile_m, item.tile_n, item.stages)
            for item in self.roots
        )
        if not roots or len({candidate_id(item) for item in roots}) != len(roots):
            raise GpuSearchError("campaign roots must be nonempty and unique by numeric content")
        object.__setattr__(self, "roots", roots)
        if len(set(self.rewrites)) != len(self.rewrites):
            raise GpuSearchError("campaign rewrites must be unique")

    @property
    def id(self) -> CampaignId:
        return campaign_id(self)

    def encode(self) -> bytes:
        return campaign_context_bytes(self)


def _budget_value(budget: SearchBudget) -> list[JsonValue]:
    return [budget.proposals, budget.compiles, budget.micro, budget.representative, budget.full_evaluations, float(budget.gpu_seconds), float(budget.compile_timeout_seconds), float(budget.kernel_timeout_seconds), float(budget.measurement_timeout_seconds), float(budget.vram_fraction), budget.nonimprovement_limit]


def campaign_context_bytes(context: CampaignContext) -> bytes:
    search_context = _document(search_context_bytes(context.context), _CONTEXT_SCHEMA)
    value: dict[str, JsonValue] = {"acquisition": [context.acquisition.kind.value, context.acquisition.exploration, context.acquisition.improvement, context.acquisition.seed, context.acquisition.mode.value], "architecture": context.architecture.value, "available_vram_bytes": context.available_vram_bytes, "budget": _budget_value(context.budget), "context": search_context, "operation_family": context.operation_family.value, "rewrites": [[item.kind.value, item.delta, item.mode.value] for item in context.rewrites], "roots": [[item.tile_m, item.tile_n, item.stages] for item in context.roots], "schema": _CAMPAIGN_SCHEMA, "seed": context.seed, "suite": context.suite.value, "version": _VERSION}
    return bytes(canonical_json_bytes(value))


def campaign_id(context: CampaignContext) -> CampaignId:
    return CampaignId(sha256_id(campaign_context_bytes(context)))


def decode_campaign_context(encoded: bytes) -> CampaignContext:
    value = _document(encoded, _CAMPAIGN_SCHEMA)
    required = {"acquisition", "architecture", "available_vram_bytes", "budget", "context", "operation_family", "rewrites", "roots", "schema", "seed", "suite", "version"}
    if set(value) != required or not isinstance(value["context"], dict):
        raise GpuSearchError("campaign context codec fields are invalid")
    acquisition, budget = _list(value["acquisition"], "acquisition"), _list(value["budget"], "budget")
    rewrites_value, roots_value = _list(value["rewrites"], "rewrites"), _list(value["roots"], "roots")
    if len(acquisition) != 5 or len(budget) != 11:
        raise GpuSearchError("campaign context codec cardinality is invalid")
    try:
        rewrite_parts = tuple(_list(item, "rewrite") for item in rewrites_value)
        root_parts = tuple(_list(item, "root") for item in roots_value)
        if any(len(item) != 3 for item in rewrite_parts) or any(len(item) != 3 for item in root_parts):
            raise GpuSearchError("campaign rewrite or root shape is invalid")
        rewrites = tuple(RegisteredRewrite(RewriteKind(_text(item[0], "rewrite kind")), _integer(item[1], "rewrite delta"), RewriteMode(_text(item[2], "rewrite mode"))) for item in rewrite_parts)
        roots = tuple(CandidateParameters("canonical", _integer(item[0], "root tile_m"), _integer(item[1], "root tile_n"), _integer(item[2], "root stages")) for item in root_parts)
        result = CampaignContext(decode_search_context(canonical_json_bytes(value["context"])), _integer(value["seed"], "seed"), OperationFamily(_text(value["operation_family"], "operation family")), Architecture(_text(value["architecture"], "architecture")), SearchSuite(_text(value["suite"], "suite")), SearchBudget(_integer(budget[0], "proposals"), _integer(budget[1], "compiles"), _integer(budget[2], "micro"), _integer(budget[3], "representative"), _integer(budget[4], "full evaluations"), _number(budget[5], "GPU seconds"), _number(budget[6], "compile timeout"), _number(budget[7], "kernel timeout"), _number(budget[8], "measurement timeout"), _number(budget[9], "VRAM fraction"), _integer(budget[10], "nonimprovement limit")), AcquisitionParameters(AcquisitionKind(_text(acquisition[0], "acquisition kind")), _number(acquisition[1], "exploration"), _number(acquisition[2], "improvement"), _integer(acquisition[3], "acquisition seed"), AblationMode(_text(acquisition[4], "ablation mode"))), rewrites, roots, _integer(value["available_vram_bytes"], "available VRAM"))
    except ValueError as error:
        raise GpuSearchError("campaign context enum is invalid") from error
    if campaign_context_bytes(result) != encoded:
        raise GpuSearchError("campaign context bytes are not canonical")
    return result


def proposal_id(context: CampaignContext, ordinal: int, schedule: ArtifactId, lineage: str) -> ProposalId:
    if ordinal < 0 or not lineage:
        raise GpuSearchError("proposal ordinal and lineage must be nonblank and nonnegative")
    return ProposalId(sha256_id(canonical_json_bytes({"campaign_id": campaign_id(context), "lineage": lineage, "ordinal": ordinal, "schedule_id": _hash(str(schedule)), "schema": _PROPOSAL_SCHEMA, "version": _VERSION})))


__all__ = ("CampaignContext", "SearchCacheIdentity", "SearchContext", "campaign_context_bytes", "campaign_id", "candidate_id", "canonical_candidate_id", "canonical_schedule_id", "decode_campaign_context", "decode_search_cache_identity", "decode_search_context", "proposal_id", "schedule_id", "search_cache_identity_bytes", "search_context_bytes")
