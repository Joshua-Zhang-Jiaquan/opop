from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum, unique

from opop.gpu.contracts import CheckStatus, ContentId, VerificationCheck

from ._hashing import summary_digest
from .errors import VerificationInputError


@unique
class SanitizerKind(StrEnum):
    MEMCHECK = "memcheck"
    RACECHECK = "racecheck"


@dataclass(frozen=True, slots=True)
class SanitizerEvidence:
    kind: SanitizerKind
    tool_version: str
    clean: bool
    log_id: ContentId

    def __post_init__(self) -> None:
        if type(self.kind) is not SanitizerKind:
            raise VerificationInputError("sanitizer.kind", "unsupported sanitizer")
        if not self.tool_version:
            raise VerificationInputError("sanitizer.tool_version", "must not be empty")


def sanitizer_checks(evidence: tuple[SanitizerEvidence, ...]) -> tuple[VerificationCheck, ...]:
    by_kind: dict[SanitizerKind, SanitizerEvidence] = {}
    for item in evidence:
        if item.kind in by_kind:
            raise VerificationInputError("sanitizer.evidence", f"duplicate {item.kind.value}")
        by_kind[item.kind] = item
    checks: list[VerificationCheck] = []
    for kind in SanitizerKind:
        found = by_kind.get(kind)
        if found is None:
            checks.append(
                VerificationCheck(
                    f"evidence.sanitizer_{kind.value}",
                    CheckStatus.UNAVAILABLE,
                    summary_digest("sanitizer", {"kind": kind.value, "source": "synthetic", "status": "absent"}),
                ),
            )
        else:
            status = CheckStatus.PASS if found.clean else CheckStatus.FAIL
            checks.append(VerificationCheck(f"evidence.sanitizer_{kind.value}", status, found.log_id))
    return tuple(checks)
