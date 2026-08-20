from __future__ import annotations

from ._decode import JsonValue, Reader, string_value
from .enums import CheckStatus, MeasurementStatus, PairOrder, VerificationStatus
from .evidence import LineageManifest, Measurement, TimingPair, VerificationCheck, VerificationReport
from .ids import CandidateId, ContentId, EnvironmentId, MeasurementId, SuiteId, VerificationReportId


def _check(value: JsonValue, path: str) -> VerificationCheck:
    reader = Reader.exact(value, path, ("name", "status", "evidence_id"))
    evidence = reader.optional_string("evidence_id")
    return VerificationCheck(
        reader.string("name"),
        reader.enum("status", CheckStatus),
        None if evidence is None else ContentId(evidence),
    )


def decode_verification(value: JsonValue) -> VerificationReport:
    reader = Reader.exact(
        value,
        "$.payload",
        ("id", "candidate_id", "environment_id", "suite_id", "status", "checks", "reference_id", "binary_id", "tolerance_id"),
    )
    checks = tuple(_check(item, f"$.payload.checks[{index}]") for index, item in enumerate(reader.array("checks")))
    return VerificationReport(
        VerificationReportId(reader.string("id")),
        CandidateId(reader.string("candidate_id")),
        EnvironmentId(reader.string("environment_id")),
        SuiteId(reader.string("suite_id")),
        reader.enum("status", VerificationStatus),
        checks,
        ContentId(reader.string("reference_id")),
        ContentId(reader.string("binary_id")),
        ContentId(reader.string("tolerance_id")),
    )


def _timing(value: JsonValue, path: str) -> TimingPair:
    reader = Reader.exact(value, path, ("order", "baseline_ns", "candidate_ns"))
    return TimingPair(reader.enum("order", PairOrder), reader.integer("baseline_ns"), reader.integer("candidate_ns"))


def decode_measurement(value: JsonValue) -> Measurement:
    reader = Reader.exact(
        value,
        "$.payload",
        ("id", "candidate_id", "suite_id", "environment_id", "status", "pairs", "throughput_ratio", "gpu_seconds", "peak_memory_bytes"),
    )
    pairs = tuple(_timing(item, f"$.payload.pairs[{index}]") for index, item in enumerate(reader.array("pairs")))
    return Measurement(
        MeasurementId(reader.string("id")),
        CandidateId(reader.string("candidate_id")),
        SuiteId(reader.string("suite_id")),
        EnvironmentId(reader.string("environment_id")),
        reader.enum("status", MeasurementStatus),
        pairs,
        reader.number("throughput_ratio"),
        reader.number("gpu_seconds"),
        reader.integer("peak_memory_bytes"),
    )


def decode_lineage(value: JsonValue) -> LineageManifest:
    reader = Reader.exact(value, "$.payload", ("candidate_id", "parent_ids", "transformations", "seed", "generation"))
    parents = tuple(CandidateId(string_value(item, f"$.payload.parent_ids[{index}]")) for index, item in enumerate(reader.array("parent_ids")))
    transformations = tuple(string_value(item, f"$.payload.transformations[{index}]") for index, item in enumerate(reader.array("transformations")))
    return LineageManifest(
        CandidateId(reader.string("candidate_id")),
        parents,
        transformations,
        reader.integer("seed"),
        reader.integer("generation"),
    )
