from __future__ import annotations

import json
import math
from hashlib import sha256
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from .domain import Method

_SCHEMA: Final[str] = "opop.task22.final-results.v1"
_SUMMARY_SCHEMA: Final[str] = "opop.task22.novelty-summary.v1"
_BASELINES: Final[tuple[Method, ...]] = tuple(method for method in Method if method is not Method.FULL_AUTORESEARCH)


class CellStatus(StrEnum):
    COMPLETE = "complete"
    FAILED = "failed"
    MISSING = "missing"


class PriorArtStatus(StrEnum):
    COMPLETE_NO_DISTINCTION = "complete_no_distinction"
    POSITIVE_NO_DISTINCTION = "positive_no_distinction"
    INCOMPLETE = "incomplete"


class NoveltyVerdict(StrEnum):
    SUPPORTED = "supported"
    NOT_SUPPORTED = "not_supported"
    UNRESOLVED = "unresolved"


@dataclass(frozen=True, slots=True)
class BaselineCell:
    method: Method
    status: CellStatus
    lcb: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.lcb):
            raise ValueError("baseline LCB must be finite")


@dataclass(frozen=True, slots=True)
class FinalResults:
    prior_art: PriorArtStatus
    full_method: CellStatus
    baselines: tuple[BaselineCell, ...]
    environment_invalid: bool
    inconclusive: bool

    def __post_init__(self) -> None:
        methods = tuple(cell.method for cell in self.baselines)
        expected = tuple(method for method in _BASELINES if method in methods)
        if methods != expected or len(methods) != len(set(methods)):
            raise ValueError("final results baseline methods must be unique and canonical")


def evaluate_novelty(results: FinalResults | None) -> NoveltyVerdict:
    if results is None:
        return NoveltyVerdict.UNRESOLVED
    if results.full_method is CellStatus.FAILED or results.prior_art is PriorArtStatus.POSITIVE_NO_DISTINCTION:
        return NoveltyVerdict.NOT_SUPPORTED
    incomplete = results.prior_art is PriorArtStatus.INCOMPLETE
    baseline_incomplete = len(results.baselines) != len(_BASELINES) or any(cell.status is not CellStatus.COMPLETE or cell.lcb == 0 for cell in results.baselines)
    if incomplete or baseline_incomplete or results.environment_invalid or results.inconclusive:
        return NoveltyVerdict.UNRESOLVED
    if all(cell.lcb > 0 for cell in results.baselines):
        return NoveltyVerdict.SUPPORTED
    return NoveltyVerdict.NOT_SUPPORTED


def final_results_bytes(results: FinalResults) -> bytes:
    payload = {
        "baselines": [{"lcb": cell.lcb, "method": cell.method.value, "status": cell.status.value} for cell in results.baselines],
        "environment_invalid": results.environment_invalid,
        "full_method": results.full_method.value,
        "inconclusive": results.inconclusive,
        "prior_art": results.prior_art.value,
        "schema": _SCHEMA,
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8") + b"\n"


def load_final_results(encoded: bytes) -> FinalResults:
    try:
        raw = json.loads(encoded)
    except json.JSONDecodeError as error:
        raise ValueError("final results are not JSON") from error
    if not isinstance(raw, dict) or set(raw) != {"schema", "prior_art", "full_method", "baselines", "environment_invalid", "inconclusive"}:
        raise ValueError("final results schema is invalid")
    if raw["schema"] != _SCHEMA or not isinstance(raw["baselines"], list) or not isinstance(raw["environment_invalid"], bool) or not isinstance(raw["inconclusive"], bool):
        raise ValueError("final results fields are invalid")
    try:
        baselines: list[BaselineCell] = []
        for cell in raw["baselines"]:
            if not isinstance(cell, dict) or set(cell) != {"method", "status", "lcb"} or not isinstance(cell["lcb"], (int, float)) or isinstance(cell["lcb"], bool):
                raise ValueError("final results baseline cell is invalid")
            baselines.append(BaselineCell(Method(cell["method"]), CellStatus(cell["status"]), cell["lcb"]))
        results = FinalResults(PriorArtStatus(raw["prior_art"]), CellStatus(raw["full_method"]), tuple(baselines), raw["environment_invalid"], raw["inconclusive"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("final results values are invalid") from error
    if encoded != final_results_bytes(results):
        raise ValueError("final results are not canonical")
    return results


def novelty_summary_bytes(results: FinalResults | None) -> bytes:
    final_results = None if results is None else json.loads(final_results_bytes(results))
    payload = {
        "final_results": final_results,
        "final_results_sha256": None if results is None else sha256(final_results_bytes(results)).hexdigest(),
        "schema": _SUMMARY_SCHEMA,
        "verdict": evaluate_novelty(results).value,
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8") + b"\n"


def load_novelty_summary(encoded: bytes) -> FinalResults | None:
    try:
        raw = json.loads(encoded)
    except json.JSONDecodeError as error:
        raise ValueError("novelty summary is not JSON") from error
    if not isinstance(raw, dict) or set(raw) != {"schema", "final_results", "final_results_sha256", "verdict"} or raw["schema"] != _SUMMARY_SCHEMA:
        raise ValueError("novelty summary schema is invalid")
    if raw["final_results"] is None:
        results = None
    else:
        results = load_final_results(json.dumps(raw["final_results"], sort_keys=True, separators=(",", ":")).encode("utf-8") + b"\n")
    if encoded != novelty_summary_bytes(results):
        raise ValueError("novelty summary does not bind input and verdict")
    return results
