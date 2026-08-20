from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from opop.gpu.contracts import Backend, CandidateId, ContentId, EnvironmentId
from opop.gpu.runtime.dispatch import DispatchShape, FrozenPortfolio, Target

from .laces_checkpoint import SealedLacesCheckpoint
from .laces_conversion import SealReceipt


class FixtureProvenanceError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class FixtureProvenance:
    package: Path
    source: Path
    receipt: SealReceipt
    checkpoint: SealedLacesCheckpoint
    portfolio: FrozenPortfolio
    portfolio_document: bytes
    shape: DispatchShape
    target: Target
    backend: Backend
    candidate_id: CandidateId
    candidate_source_id: ContentId
    candidate_binary_id: ContentId
    report_digest: ContentId
    environment_id: EnvironmentId
    target_sm: int
    source_sha256: str
