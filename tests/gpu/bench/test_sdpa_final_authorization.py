from __future__ import annotations

import base64
import json
import os
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from opop.gpu.bench import sdpa_authorization, sdpa_capability
from opop.gpu.bench.sdpa import (
    ArtifactInputs,
    CampaignToken,
    FinalEvaluatorLaunchRequest,
    FinalProtocolError,
    freeze_portfolio,
    launch_final_evaluator,
)


def _artifacts(tmp_path: Path) -> ArtifactInputs:
    return ArtifactInputs(
        b'{"dispatches":[],"schema_version":1,"state":"frozen"}\n',
        b"source\n",
        b"registry\n",
        b"config\n",
        b"environment\n",
        b"report\n",
        b"binary\n",
        tmp_path / "promotion.json",
    )


def _canonical(value: dict[str, int | str]) -> bytes:
    return (json.dumps(value, allow_nan=False, separators=(",", ":"), sort_keys=True) + "\n").encode(
        "ascii"
    )


def _signer(monkeypatch: pytest.MonkeyPatch) -> Ed25519PrivateKey:
    private_key = Ed25519PrivateKey.generate()
    public_key = private_key.public_key().public_bytes(
        serialization.Encoding.Raw,
        serialization.PublicFormat.Raw,
    )
    monkeypatch.setattr(sdpa_authorization, "_TRUSTED_EVALUATOR_PUBLIC_KEY", public_key)
    return private_key


def _descriptor(
    private_key: Ed25519PrivateKey,
    token: CampaignToken,
    proof_digest: str,
    destination: Path,
    *,
    campaign: str | None = None,
    evaluator_pid: int | None = None,
    schema_version: int = 1,
    signature: bytes | None = None,
    task7_digest: str = "a" * 64,
) -> bytes:
    claims = {
        "campaign_sha256": campaign or sdpa_capability._campaign_identity(token),
        "destination": str(destination.resolve(strict=False)),
        "evaluator_pid": os.getpid() if evaluator_pid is None else evaluator_pid,
        "freeze_proof_sha256": proof_digest,
        "schema_version": schema_version,
        "suite_id": "opop-sdpa-final-evaluator-v1",
        "task7_capability_sha256": task7_digest,
    }
    signed = private_key.sign(_canonical(claims)) if signature is None else signature
    return _canonical({**claims, "signature": base64.b64encode(signed).decode("ascii")})


def _permission(
    tmp_path: Path,
    private_key: Ed25519PrivateKey,
    token: CampaignToken,
    proof_digest: str,
    destination: Path,
    descriptor: bytes | None = None,
    isolation: sdpa_authorization.IsolationProof | None = None,
):
    return sdpa_authorization.ExternalEvaluatorPermission(
        descriptor or _descriptor(private_key, token, proof_digest, destination),
        isolation or sdpa_authorization.IsolationProof("task7_evaluator", "a" * 64),
    )


def test_production_module_has_no_importable_synthetic_or_test_permission_issuer() -> None:
    # Given the production capability module.
    forbidden = {"_issue_test_permission", "issue_test_permission", "synthetic_permission"}

    # When its importable surface is inspected.
    # Then no synthetic or test authority issuer is present.
    assert forbidden.isdisjoint(vars(sdpa_capability))


def test_permission_when_descriptor_is_missing_then_stays_awaiting_external_inputs() -> None:
    # Given a final launch without an inherited evaluator authorization descriptor.
    permission = sdpa_authorization.ExternalEvaluatorPermission.unavailable()

    # Then it does not mint AVAILABLE authority.
    assert permission.awaiting_external_evaluator_inputs


def test_launch_rejects_registry_injected_constructed_permission_before_sink_creation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given an attacker-created AVAILABLE permission inserted into the mutable issuance registry.
    proof = freeze_portfolio(_artifacts(tmp_path))
    token = CampaignToken("injected", tmp_path / "token.json")
    destination = tmp_path / "result.json"
    permission = sdpa_authorization.ExternalEvaluatorPermission(b"attacker-controlled")
    monkeypatch.setattr(sdpa_capability, "_PERMISSIONS", {"attacker-controlled": permission}, raising=False)

    # When the forged permission reaches the final launch boundary.
    # Then no writable sink is minted from mutable process state.
    with pytest.raises(FinalProtocolError, match="external evaluator authorization"):
        launch_final_evaluator(FinalEvaluatorLaunchRequest(permission, token, proof, destination))
    assert not destination.exists()


@pytest.mark.parametrize(
    "kind",
    [
        "unsigned",
        "forged",
        "retired",
        "wrong_campaign",
        "wrong_destination",
        "wrong_pid",
        "wrong_proof",
        "wrong_task7",
    ],
)
def test_permission_rejects_hostile_external_authorization(
    kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given a descriptor whose signed claims are absent, forged, retired, or bound to another launch.
    proof = freeze_portfolio(_artifacts(tmp_path))
    token = CampaignToken("primary", tmp_path / "token.json")
    destination = tmp_path / "result.json"
    signer = _signer(monkeypatch)
    match kind:
        case "unsigned":
            descriptor = _descriptor(signer, token, proof.digest, destination, signature=b"")
        case "forged":
            descriptor = _descriptor(Ed25519PrivateKey.generate(), token, proof.digest, destination)
        case "retired":
            descriptor = _descriptor(signer, token, proof.digest, destination, schema_version=0)
        case "wrong_campaign":
            descriptor = _descriptor(signer, token, proof.digest, destination, campaign="b" * 64)
        case "wrong_destination":
            descriptor = _descriptor(signer, token, proof.digest, tmp_path / "other.json")
        case "wrong_pid":
            descriptor = _descriptor(signer, token, proof.digest, destination, evaluator_pid=0)
        case "wrong_proof":
            descriptor = _descriptor(signer, token, "c" * 64, destination)
        case "wrong_task7":
            descriptor = _descriptor(signer, token, proof.digest, destination, task7_digest="z" * 64)
        case unreachable:
            pytest.fail(f"unexpected hostile descriptor kind: {unreachable}")

    # When the final launch boundary re-verifies the authorization descriptor.
    permission = _permission(tmp_path, signer, token, proof.digest, destination, descriptor)

    # Then the final authority boundary rejects it.
    with pytest.raises(FinalProtocolError, match="external evaluator authorization"):
        launch_final_evaluator(FinalEvaluatorLaunchRequest(permission, token, proof, destination))


def test_launch_rejects_a_mutated_or_copied_descriptor_before_sink_creation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given a signed descriptor copied to a different campaign and a permission mutated after construction.
    proof = freeze_portfolio(_artifacts(tmp_path))
    token = CampaignToken("primary", tmp_path / "token.json")
    destination = tmp_path / "result.json"
    signer = _signer(monkeypatch)
    descriptor = _descriptor(signer, token, proof.digest, destination)
    copied_permission = sdpa_authorization.ExternalEvaluatorPermission(descriptor)
    mutated_permission = sdpa_authorization.ExternalEvaluatorPermission(descriptor)
    object.__setattr__(mutated_permission, "authorization_descriptor", b"mutated")

    # When copied or mutated permission data reaches launch.
    # Then launch rejects both before allocating a sink.
    with pytest.raises(FinalProtocolError, match="external evaluator authorization"):
        launch_final_evaluator(
            FinalEvaluatorLaunchRequest(
                copied_permission,
                CampaignToken("copied", tmp_path / "copied-token.json"),
                proof,
                destination,
            )
        )
    with pytest.raises(FinalProtocolError, match="external evaluator authorization"):
        launch_final_evaluator(FinalEvaluatorLaunchRequest(mutated_permission, token, proof, destination))
    assert not destination.exists()


def test_launch_rejects_a_signed_descriptor_with_the_wrong_task7_binding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given a valid signature whose task7 digest differs from the expected evaluator isolation proof.
    proof = freeze_portfolio(_artifacts(tmp_path))
    token = CampaignToken("task7", tmp_path / "token.json")
    destination = tmp_path / "result.json"
    signer = _signer(monkeypatch)
    descriptor = _descriptor(signer, token, proof.digest, destination, task7_digest="b" * 64)
    permission = _permission(tmp_path, signer, token, proof.digest, destination, descriptor)

    # When launch re-verifies the descriptor against the expected task7 capability binding.
    # Then it denies the mismatched signed authorization before creating a sink.
    with pytest.raises(FinalProtocolError, match="validated evaluator permission"):
        launch_final_evaluator(FinalEvaluatorLaunchRequest(permission, token, proof, destination))
    assert not destination.exists()


@pytest.mark.skipif(os.name != "posix", reason="final evaluator launches require POSIX directory-FD pinning")
def test_signed_matching_authorization_permits_only_its_bound_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given an ephemeral evaluator key and a signed descriptor bound to one final launch.
    proof = freeze_portfolio(_artifacts(tmp_path))
    token = CampaignToken("primary", tmp_path / "token.json")
    destination = tmp_path / "result.json"
    permission = _permission(tmp_path, _signer(monkeypatch), token, proof.digest, destination)

    # When the matching launch is requested.
    launch = launch_final_evaluator(FinalEvaluatorLaunchRequest(permission, token, proof, destination))

    # Then only that destination receives a launch capability.
    assert launch.sink.output_path == destination.resolve(strict=False)
    with pytest.raises(FinalProtocolError, match="validated evaluator permission"):
        launch_final_evaluator(FinalEvaluatorLaunchRequest(permission, token, proof, tmp_path / "other.json"))


def test_launch_when_directory_fd_pinning_is_unavailable_then_denies(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Given a valid signed authorization on a platform without POSIX directory descriptors.
    proof = freeze_portfolio(_artifacts(tmp_path))
    token = CampaignToken("non-posix", tmp_path / "token.json")
    destination = tmp_path / "result.json"
    permission = _permission(tmp_path, _signer(monkeypatch), token, proof.digest, destination)
    monkeypatch.setattr(sdpa_capability.os, "name", "nt")

    # When final launch attempts to pin its result directory.
    # Then it fails closed before issuing a writable sink.
    with pytest.raises(FinalProtocolError, match="POSIX directory descriptor"):
        launch_final_evaluator(FinalEvaluatorLaunchRequest(permission, token, proof, destination))
