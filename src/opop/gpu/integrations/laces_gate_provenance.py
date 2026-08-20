from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from opop.gpu.runtime.dispatch import DispatchMode, DispatchSelection, decode_portfolio, dispatch, encode_portfolio

from .laces_checkpoint import load_sealed_checkpoint
from .laces_conversion import seal_tensors
from .laces_gate_provenance_fixture import _SCALAR_CONFIG, _VOCABULARY, dispatch_fixture
from .laces_gate_provenance_types import FixtureProvenance, FixtureProvenanceError
from .laces_manifest import CheckpointSealError, sha256_file, tensor_records
from .laces_provenance import DoneClaim


def _require(condition: bool, detail: str) -> None:
    if not condition:
        raise FixtureProvenanceError(detail)


@contextmanager
def verified_fixture_provenance() -> Generator[FixtureProvenance, None, None]:
    """Yield a fully retained Task16 checkpoint and Task18 dispatch fixture."""
    with TemporaryDirectory(prefix="opop-laces-gate-") as temporary_directory:
        root = Path(temporary_directory)
        source = root / "source.pt"
        torch.save({"trajectory_dit.weight": torch.tensor([1.0])}, source)
        source_sha256 = sha256_file(source)
        expected_schema = tensor_records({"trajectory_denoiser.weight": torch.tensor([1.0])})
        package = root / "sealed"
        receipt = seal_tensors(
            source,
            package,
            _SCALAR_CONFIG,
            _VOCABULARY,
            source_sha256=source_sha256,
            expected_schema=expected_schema,
        )
        checkpoint = load_sealed_checkpoint(
            package, expected_manifest_sha256=receipt.manifest_sha256
        )
        portfolio, document, shape, target, backend = dispatch_fixture()
        evidence = portfolio.rules[0].evidence
        candidate = evidence.candidate
        if candidate.source_id is None or candidate.binary_id is None:
            raise FixtureProvenanceError("fixture candidate identities are incomplete")
        yield FixtureProvenance(
            package,
            source,
            receipt,
            checkpoint,
            portfolio,
            document,
            shape,
            target,
            backend,
            candidate.id,
            candidate.source_id,
            candidate.binary_id,
            evidence.report_digest,
            evidence.environment.id,
            target.sm,
            source_sha256,
        )


def validate_fixture_provenance(provenance: FixtureProvenance) -> DoneClaim:
    """Rehash, reload, replay, and dispatch the retained fixture exactly."""
    try:
        _require(
            sha256_file(provenance.source) == provenance.source_sha256, "source identity is stale"
        )
        checkpoint = load_sealed_checkpoint(
            provenance.package,
            expected_manifest_sha256=provenance.receipt.manifest_sha256,
        )
        _require(
            checkpoint.done_claim == provenance.checkpoint.done_claim, "checkpoint claim is stale"
        )
        _require(
            encode_portfolio(provenance.portfolio) == provenance.portfolio_document,
            "portfolio identity is stale",
        )
        portfolio = decode_portfolio(provenance.portfolio_document)
    except (CheckpointSealError, OSError, ValueError) as error:
        raise FixtureProvenanceError("checkpoint or portfolio replay failed") from error
    _require(
        portfolio.target.sm == provenance.target_sm == provenance.target.sm, "SM identity is stale"
    )
    _require(portfolio.target == provenance.target, "target identity is stale")
    evidence = portfolio.rules[0].evidence
    candidate = evidence.candidate
    _require(candidate.id == provenance.candidate_id, "candidate identity is stale")
    _require(
        candidate.source_id == provenance.candidate_source_id, "candidate source identity is stale"
    )
    _require(
        candidate.binary_id == provenance.candidate_binary_id, "candidate binary identity is stale"
    )
    _require(evidence.report_digest == provenance.report_digest, "report identity is stale")
    _require(evidence.environment.id == provenance.environment_id, "environment identity is stale")
    _require(
        dispatch(
            portfolio,
            provenance.shape,
            provenance.target,
            provenance.backend,
            DispatchMode.BENCHMARK,
        )
        == DispatchSelection(provenance.candidate_id),
        "dispatch identity is stale",
    )
    return checkpoint.done_claim


__all__ = (
    "FixtureProvenance",
    "FixtureProvenanceError",
    "validate_fixture_provenance",
    "verified_fixture_provenance",
)
