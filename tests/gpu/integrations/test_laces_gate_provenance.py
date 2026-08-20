from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from opop.gpu.contracts import Backend, ContentId, EnvironmentId
from opop.gpu.integrations.laces_gate_provenance import (
    FixtureProvenanceError,
    validate_fixture_provenance,
    verified_fixture_provenance,
)
from opop.gpu.runtime.dispatch import DispatchMode, dispatch


def test_verified_fixture_provenance_replays_checkpoint_and_dispatch_identities() -> None:
    # Given the retained Task16 package and Task18 dispatch fixture.
    with verified_fixture_provenance() as provenance:
        # When provenance is rehashed, replayed, and dispatched.
        claim = validate_fixture_provenance(provenance)

        # Then the synthetic DoneClaim is returned after exact identity replay.
        assert claim == provenance.checkpoint.done_claim
        assert (
            dispatch(
                provenance.portfolio,
                provenance.shape,
                provenance.target,
                provenance.backend,
                DispatchMode.BENCHMARK,
            ).candidate_id
            == provenance.candidate_id
        )


@pytest.mark.parametrize(
    "mutation",
    ["checkpoint", "source", "binary", "report", "environment", "sm", "backend", "portfolio"],
)
def test_validator_rejects_stale_or_tampered_fixture_identity(mutation: str) -> None:
    # Given one exact retained provenance fixture.
    with verified_fixture_provenance() as provenance:
        # When one checkpoint, evidence, target, backend, or codec identity is changed.
        match mutation:
            case "checkpoint":
                (provenance.package / "manifest.json").write_bytes(b"{}")
                altered = provenance
            case "source":
                provenance.source.write_bytes(b"stale-source")
                altered = provenance
            case "binary":
                altered = replace(provenance, candidate_binary_id=ContentId("sha256:" + "9" * 64))
            case "report":
                altered = replace(provenance, report_digest=ContentId("sha256:" + "9" * 64))
            case "environment":
                altered = replace(provenance, environment_id=EnvironmentId("environment.stale"))
            case "sm":
                altered = replace(provenance, target_sm=90)
            case "backend":
                altered = replace(provenance, backend=Backend.CUDA)
            case "portfolio":
                altered = replace(
                    provenance,
                    portfolio_document=provenance.portfolio_document.replace(
                        b'"digest":"', b'"digest":"0', 1
                    ),
                )
            case unreachable:
                raise AssertionError(unreachable)

        # Then no stale identity can yield a DoneClaim.
        with pytest.raises(FixtureProvenanceError):
            validate_fixture_provenance(altered)


def test_verified_fixture_provenance_removes_owned_temporary_package() -> None:
    # Given a retained fixture whose package exists during the gate lifetime.
    with verified_fixture_provenance() as provenance:
        package = provenance.package
        assert package.is_dir()

    # When the context exits.
    # Then the owned synthetic package is removed.
    assert not Path(package).exists()
