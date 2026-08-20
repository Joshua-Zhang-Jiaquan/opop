from __future__ import annotations

from dataclasses import dataclass

from ._validation import require, require_enum, require_target_sm, require_unique
from .enums import DType, RegionKind
from .ids import (
    CandidateId,
    PortfolioId,
    RuleId,
    VerificationReportId,
    validate_identifier,
)


@dataclass(frozen=True, slots=True)
class ShapeRange:
    axis: str
    minimum: int
    maximum: int
    multiple_of: int = 1

    def __post_init__(self) -> None:
        require(self.axis != "", "dispatch.shape.axis", "must not be empty")
        require(self.minimum >= 1, "dispatch.shape.minimum", "must be positive")
        require(self.maximum >= self.minimum, "dispatch.shape.maximum", "must not be below minimum")
        require(self.multiple_of >= 1, "dispatch.shape.multiple_of", "must be positive")
        first_valid = ((self.minimum + self.multiple_of - 1) // self.multiple_of) * self.multiple_of
        require(first_valid <= self.maximum, "dispatch.shape", "range has no valid multiple")


@dataclass(frozen=True, slots=True)
class DispatchRule:
    id: RuleId
    candidate_id: CandidateId
    verification_report_id: VerificationReportId
    region_kind: RegionKind
    dtype: DType
    target_sm: int
    shape_ranges: tuple[ShapeRange, ...]
    priority: int

    def __post_init__(self) -> None:
        require_enum(self.region_kind, RegionKind, "dispatch.rule.region_kind")
        require_enum(self.dtype, DType, "dispatch.rule.dtype")
        validate_identifier(self.id, "dispatch.rule.id")
        validate_identifier(self.candidate_id, "dispatch.rule.candidate_id")
        validate_identifier(self.verification_report_id, "dispatch.rule.verification_report_id")
        require_target_sm(self.target_sm, "dispatch.rule.target_sm")
        require(self.priority >= 0, "dispatch.rule.priority", "must be nonnegative")
        require_unique(tuple(shape.axis for shape in self.shape_ranges), "dispatch.rule.shape_ranges")


@dataclass(frozen=True, slots=True)
class DispatchPortfolio:
    id: PortfolioId
    target_sm: int
    rules: tuple[DispatchRule, ...]
    reference_fallback: CandidateId | None
    frozen: bool

    def __post_init__(self) -> None:
        validate_identifier(self.id, "dispatch.portfolio.id")
        require_target_sm(self.target_sm, "dispatch.portfolio.target_sm")
        require(len(self.rules) > 0, "dispatch.portfolio.rules", "must not be empty")
        require_unique(tuple(rule.id for rule in self.rules), "dispatch.portfolio.rules")
        for rule in self.rules:
            require(rule.target_sm == self.target_sm, "dispatch.portfolio.rules", "target SM differs")
        if self.reference_fallback is not None:
            validate_identifier(self.reference_fallback, "dispatch.portfolio.reference_fallback")
