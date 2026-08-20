from __future__ import annotations

from ._decode import JsonValue, Reader
from .enums import DType, RegionKind
from .ids import CandidateId, PortfolioId, RuleId, VerificationReportId
from .portfolios import DispatchPortfolio, DispatchRule, ShapeRange


def _shape_range(value: JsonValue, path: str) -> ShapeRange:
    reader = Reader.exact(value, path, ("axis", "minimum", "maximum", "multiple_of"))
    return ShapeRange(
        reader.string("axis"),
        reader.integer("minimum"),
        reader.integer("maximum"),
        reader.integer("multiple_of"),
    )


def _rule(value: JsonValue, path: str) -> DispatchRule:
    reader = Reader.exact(
        value,
        path,
        ("id", "candidate_id", "verification_report_id", "region_kind", "dtype", "target_sm", "shape_ranges", "priority"),
    )
    ranges = tuple(_shape_range(item, f"{path}.shape_ranges[{index}]") for index, item in enumerate(reader.array("shape_ranges")))
    return DispatchRule(
        RuleId(reader.string("id")),
        CandidateId(reader.string("candidate_id")),
        VerificationReportId(reader.string("verification_report_id")),
        reader.enum("region_kind", RegionKind),
        reader.enum("dtype", DType),
        reader.integer("target_sm"),
        ranges,
        reader.integer("priority"),
    )


def decode_portfolio(value: JsonValue) -> DispatchPortfolio:
    reader = Reader.exact(value, "$.payload", ("id", "target_sm", "rules", "reference_fallback", "frozen"))
    rules = tuple(_rule(item, f"$.payload.rules[{index}]") for index, item in enumerate(reader.array("rules")))
    fallback = reader.optional_string("reference_fallback")
    return DispatchPortfolio(
        PortfolioId(reader.string("id")),
        reader.integer("target_sm"),
        rules,
        None if fallback is None else CandidateId(fallback),
        reader.boolean("frozen"),
    )
