"""FA split manifest + tuning/final leakage audit (plan todo 10).

Binds the preregistration (todo 2) to the two published SDPA suites:

* the TUNING suite ``sdpa-tuning-v1`` (128 cases, public axes subset) — the
  only cases search and campaigns may ever touch;
* the held-out FINAL suite ``sdpa-final-v1`` (128 cases, one-shot vault) —
  never enumerated into search; its shapes are carried here ONLY as the
  disjointness census the leakage audit checks against.

The :class:`SplitManifest` is sealed by a SHA-256 hash over canonical bytes
(same scheme as the preregistration); :func:`audit_split_leakage` is the
fail-closed gate every campaign runs before touching a case: preregistration
binding, sole architecture, suite identities/counts, axis-grid case counts, and
tuning-vs-final shape-census disjointness. A failed audit is evidence, never a
warning.

Case materialization (:func:`tuning_cases`, :func:`tuning_suite_manifest`)
lowers the tuning axes to ``SdpaProblem`` / ``SuiteManifest`` records for the
emit/static/search machinery (todos 11-12). Enumeration order and case IDs
match ``benchmarks/gpu/sdpa_protocol.py`` exactly (cross-checked in tests).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from itertools import product
from typing import Final

from opop.gpu.contracts import (
    ContentId,
    DType,
    SuiteCase,
    SuiteCaseId,
    SuiteId,
    SuiteManifest,
    SuitePhase,
)
from opop.gpu.frontends import SdpaPhase, SdpaProblem, lower_sdpa

from . import preregistration

__all__ = [
    "FaCase",
    "LeakageAuditReport",
    "SplitError",
    "SplitManifest",
    "audit_split_leakage",
    "canonical_bytes",
    "sealed_hash",
    "split_manifest",
    "tuning_cases",
    "tuning_suite_manifest",
]

TUNING_SUITE_ID: Final = "sdpa-tuning-v1"

_DTYPES: Final[tuple[str, ...]] = ("fp16", "bf16")
_CAUSALS: Final[tuple[bool, ...]] = (False, True)
_HEAD_PAIRS: Final[tuple[tuple[int, int], ...]] = ((16, 16), (16, 4))
_HEAD_DIMS: Final[tuple[int, ...]] = (64, 128)
_PHASES: Final[tuple[str, ...]] = ("forward", "forward_backward")
_TUNING_SHAPES: Final[tuple[tuple[int, int], ...]] = (
    (1, 256),
    (1, 1024),
    (2, 256),
    (2, 1024),
)
_FINAL_SHAPES: Final[tuple[tuple[int, int], ...]] = (
    (1, 128),
    (4, 512),
    (2, 2048),
    (1, 4096),
)

_DTYPE_MAP: Final[dict[str, DType]] = {"fp16": DType.FP16, "bf16": DType.BF16}
_PHASE_MAP: Final[dict[str, SdpaPhase]] = {
    "forward": SdpaPhase.FORWARD,
    "forward_backward": SdpaPhase.FORWARD_BACKWARD,
}

# One axis row: (dtype, causal, (q_heads, kv_heads), (batch, seqlen), head_dim, phase).
_Axis = tuple[str, bool, tuple[int, int], tuple[int, int], int, str]


class SplitError(ValueError):
    """Raised when the split manifest or its preregistration binding is invalid."""


@dataclass(frozen=True, slots=True)
class SplitManifest:
    """Sealed binding of preregistration + tuning suite + held-out final census."""

    preregistration_hash: str
    architecture: str
    tuning_suite_id: str
    tuning_case_count: int
    tuning_shapes: tuple[tuple[int, int], ...]
    final_suite_id: str
    final_case_count: int
    final_shapes: tuple[tuple[int, int], ...]


@dataclass(frozen=True, slots=True)
class LeakageAuditReport:
    """Fail-closed audit verdict: every named check plus the overall verdict."""

    manifest_hash: str
    checks: tuple[tuple[str, bool], ...]

    @property
    def verdict(self) -> bool:
        return all(passed for _, passed in self.checks)

    @property
    def failed_checks(self) -> tuple[str, ...]:
        return tuple(name for name, passed in self.checks if not passed)


@dataclass(frozen=True, slots=True)
class FaCase:
    """One materialized tuning case: stable ID + lowered SDPA problem."""

    case_id: str
    problem: SdpaProblem


def _grid_case_count() -> int:
    return len(_DTYPES) * len(_CAUSALS) * len(_HEAD_PAIRS) * len(_HEAD_DIMS) * len(_PHASES)


def split_manifest(preregistration_hash: str) -> SplitManifest:
    """Build the split manifest after verifying the preregistration seal.

    Raises:
        SplitError: If the preregistration drifts from ``preregistration_hash``
            or its sealed split contract is incoherent.
    """
    manifest_doc = preregistration.manifest()
    try:
        preregistration.validate(manifest_doc, preregistration_hash)
    except preregistration.PreregistrationError as error:
        raise SplitError(str(error)) from error
    splits = manifest_doc["splits"]
    if not isinstance(splits, dict):
        raise SplitError("preregistration split contract is malformed")
    if splits.get("final") != preregistration.FINAL_SUITE or splits.get("final_case_count") != preregistration.FINAL_CASE_COUNT:
        raise SplitError("preregistration split contract is incoherent")
    per_shape = _grid_case_count()
    return SplitManifest(
        preregistration_hash,
        preregistration.ARCHITECTURE,
        TUNING_SUITE_ID,
        per_shape * len(_TUNING_SHAPES),
        _TUNING_SHAPES,
        preregistration.FINAL_SUITE,
        preregistration.FINAL_CASE_COUNT,
        _FINAL_SHAPES,
    )


def canonical_bytes(manifest: SplitManifest) -> bytes:
    """Canonical (sorted, compact, newline-terminated) JSON bytes."""
    return (
        json.dumps(asdict(manifest), allow_nan=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")


def sealed_hash(manifest: SplitManifest) -> str:
    """SHA-256 hex digest of the canonical manifest bytes."""
    return hashlib.sha256(canonical_bytes(manifest)).hexdigest()


def audit_split_leakage(manifest: SplitManifest) -> LeakageAuditReport:
    """Fail-closed leakage audit of the split (run before any campaign)."""
    checks = (
        (
            "preregistration_bound",
            manifest.preregistration_hash == preregistration.sealed_hash(),
        ),
        (
            "final_suite_matches_preregistration",
            manifest.final_suite_id == preregistration.FINAL_SUITE
            and manifest.final_case_count == preregistration.FINAL_CASE_COUNT,
        ),
        ("architecture_sole", manifest.architecture == preregistration.ARCHITECTURE),
        (
            "shape_census_disjoint",
            not set(manifest.tuning_shapes) & set(manifest.final_shapes),
        ),
        (
            "case_counts_match_axis_grid",
            manifest.tuning_case_count == _grid_case_count() * len(manifest.tuning_shapes)
            and manifest.final_case_count == _grid_case_count() * len(manifest.final_shapes),
        ),
    )
    return LeakageAuditReport(sealed_hash(manifest), checks)


def _axes(shapes: tuple[tuple[int, int], ...]) -> tuple[_Axis, ...]:
    return tuple(
        (dtype, causal, heads, (batch, seqlen), head_dim, phase)
        for dtype, causal, heads, (batch, seqlen), head_dim, phase in product(
            _DTYPES, _CAUSALS, _HEAD_PAIRS, shapes, _HEAD_DIMS, _PHASES
        )
    )


def _problem(axes: _Axis) -> SdpaProblem:
    dtype, causal, heads, shape, head_dim, phase = axes
    query_heads, key_value_heads = heads
    batch, seqlen = shape
    return SdpaProblem(
        batch,
        seqlen,
        seqlen,
        query_heads,
        key_value_heads,
        head_dim,
        _DTYPE_MAP[dtype],
        causal,
        _PHASE_MAP[phase],
    )


def tuning_cases() -> tuple[FaCase, ...]:
    """Materialize the 128 tuning cases (order/IDs match the public protocol)."""
    return tuple(
        FaCase(f"{TUNING_SUITE_ID}-{index:03d}", _problem(axes))
        for index, axes in enumerate(_axes(_TUNING_SHAPES))
    )


def tuning_suite_manifest(manifest: SplitManifest) -> SuiteManifest:
    """The tuning SuiteManifest for emit/static/search; its protocol ID binds the
    sealed split hash, so a drifted split cannot silently feed a campaign."""
    audit = audit_split_leakage(manifest)
    if not audit.verdict:
        raise SplitError(f"split leakage audit failed: {audit.failed_checks}")
    cases = tuning_cases()
    seeds = preregistration.FUSION_FA_SEEDS
    return SuiteManifest(
        SuiteId(TUNING_SUITE_ID),
        SuitePhase.TUNING,
        ContentId(f"sha256:{audit.manifest_hash}"),
        tuple(
            SuiteCase(
                SuiteCaseId(case.case_id),
                lower_sdpa(case.problem).id,
                seeds[index % len(seeds)],
            )
            for index, case in enumerate(cases)
        ),
    )
