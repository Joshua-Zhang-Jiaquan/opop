from __future__ import annotations

import base64
import json
import os
from dataclasses import replace
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from opop.gpu.bench.sdpa import (
    ArtifactInputs,
    AtomicResultSink,
    CampaignToken,
    ExternalEvaluatorPermission,
    ExternalVault,
    FinalEvaluatorLaunch,
    FinalEvaluatorLaunchRequest,
    FinalEvaluation,
    FinalProtocolError,
    FreezeProof,
    evaluate_final,
    freeze_portfolio,
    launch_final_evaluator,
    public_final_cases,
    read_sink_receipt,
)
from opop.gpu.bench import sdpa_authorization, sdpa_capability
from opop.gpu.bench.sdpa_vault import _public_axes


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


def _vault_bytes(proof_digest: str, source_sha256: str, environment_sha256: str, *, failure: str | None = "fallback") -> bytes:
    pairs = [{"baseline_ns": 100, "candidate_ns": 100, "order": "ab"}] * 25 + [
        {"baseline_ns": 100, "candidate_ns": 100, "order": "ba"}
    ] * 25
    cases = [
        {
            "axes": axes,
            "case_id": case_id,
            "executables": {"baseline": {"bytes": 1, "sha256": "b" * 64}, "generated": {"bytes": 1, "sha256": "c" * 64}},
            "failure": failure,
            "inputs": {"seed": {"bytes": 1, "sha256": "d" * 64}, "tensors": {name: {"bytes": 1, "sha256": "e" * 64} for name in ("q", "k", "v", "dout")}},
            "results": {"baseline_fp32": True, "generated_fp32": True},
            "timing": {"pairs": pairs, "warmups": 10},
        }
        for case_id, axes in zip(public_final_cases(), _public_axes(), strict=True)
    ]
    return (json.dumps({"baseline": {"build": "flash_attn:2.8.3.post1", "environment_sha256": environment_sha256, "source_sha256": source_sha256}, "cases": cases, "freeze_proof_sha256": proof_digest, "schema_version": 2, "suite_id": "sdpa-final-v1"}, separators=(",", ":"), sort_keys=True) + "\n").encode()


def _permission(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    token: CampaignToken,
    proof: FreezeProof,
    destination: Path,
) -> ExternalEvaluatorPermission:
    private_key = Ed25519PrivateKey.generate()
    public_key = private_key.public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw
    )
    monkeypatch.setattr(sdpa_authorization, "_TRUSTED_EVALUATOR_PUBLIC_KEY", public_key)
    claims = {
        "campaign_sha256": sdpa_capability._campaign_identity(token),
        "destination": str(destination.resolve(strict=False)),
        "evaluator_pid": os.getpid(),
        "freeze_proof_sha256": proof.digest,
        "schema_version": 1,
        "suite_id": "opop-sdpa-final-evaluator-v1",
        "task7_capability_sha256": "a" * 64,
    }
    descriptor = {
        **claims,
        "signature": base64.b64encode(
            private_key.sign(sdpa_capability._canonical(claims))
        ).decode("ascii"),
    }
    descriptor_path = tmp_path / f"{token.identifier}.authorization"
    descriptor_path.write_bytes(sdpa_capability._canonical(descriptor))
    return ExternalEvaluatorPermission(
        descriptor_path.read_bytes(),
        sdpa_authorization.IsolationProof("task7_evaluator", "a" * 64),
    )


def _launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, name: str = "primary"
) -> tuple[ArtifactInputs, FreezeProof, CampaignToken, ExternalEvaluatorPermission, ExternalVault, FinalEvaluatorLaunch]:
    artifacts = _artifacts(tmp_path)
    proof = freeze_portfolio(artifacts)
    token = CampaignToken(name, tmp_path / f"{name}-token.json")
    permission = _permission(tmp_path, monkeypatch, token, proof, tmp_path / f"{name}-result.json")
    vault = ExternalVault(_vault_bytes(proof.digest, proof.hashes.source, proof.hashes.environment))
    launch = launch_final_evaluator(FinalEvaluatorLaunchRequest(permission, token, proof, tmp_path / f"{name}-result.json"))
    return artifacts, proof, token, permission, vault, launch


def test_public_synthetic_permission_cannot_authorize_a_production_launch(tmp_path: Path) -> None:
    # Given publicly constructible synthetic evaluator input.
    artifacts = _artifacts(tmp_path)
    proof = freeze_portfolio(artifacts)
    permission = ExternalEvaluatorPermission.synthetic()

    # When it is presented to the production launch boundary.
    # Then test data cannot mint production authority.
    with pytest.raises(FinalProtocolError, match="validated evaluator permission"):
        launch_final_evaluator(FinalEvaluatorLaunchRequest(permission, CampaignToken("synthetic", tmp_path / "token.json"), proof, tmp_path / "result.json"))


@pytest.mark.skipif(os.name != "posix", reason="final evaluator launches require POSIX directory-FD pinning")
def test_final_failure_zeroes_report_after_owned_capabilities_are_consumed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Given a closed freeze proof and an external vault whose candidate fell back.
    artifacts, proof, token, permission, vault, launch = _launch(tmp_path, monkeypatch)

    # When the isolated evaluator consumes the single campaign capability.
    report = evaluate_final(FinalEvaluation(artifacts, proof, token, permission, vault, launch.sink))

    # Then a fallback publishes a zero report and the parent obtains only its receipt.
    assert report.score == 0.0
    assert report.lower_confidence_bound == 0.0
    assert read_sink_receipt(launch.receipt).status == "written"


def test_unavailable_or_arbitrary_sink_blocks_before_vault_io(tmp_path: Path) -> None:
    # Given unavailable evaluator inputs and a deliberately non-capability sink.
    artifacts = _artifacts(tmp_path)
    proof = freeze_portfolio(artifacts)
    vault = ExternalVault(b"not read")

    # When availability is absent, then no external vault is consumed.
    waiting = evaluate_final(FinalEvaluation(artifacts, proof, CampaignToken("waiting", tmp_path / "waiting.json"), ExternalEvaluatorPermission.unavailable(), vault, AtomicResultSink(tmp_path / "waiting-result.json")))
    assert waiting.awaiting_external_evaluator_inputs
    assert not vault._read

    # Then arbitrary result receivers are rejected before final evaluation.
    with pytest.raises(FinalProtocolError):
        evaluate_final(FinalEvaluation(artifacts, proof, CampaignToken("bad", tmp_path / "bad.json"), ExternalEvaluatorPermission(b"malformed"), vault, None))


@pytest.mark.skipif(os.name != "posix", reason="final evaluator launches require POSIX directory-FD pinning")
def test_final_evaluator_rejects_caller_selected_sink_before_token_vault_or_result_write(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Given a valid evaluator session and a caller-constructed destination.
    artifacts, proof, token, permission, vault, _launch_result = _launch(tmp_path, monkeypatch)
    caller_sink = AtomicResultSink(tmp_path / "caller-selected.json")

    # When the evaluator is handed the caller-selected sink.
    with pytest.raises(FinalProtocolError, match="sink capability"):
        evaluate_final(FinalEvaluation(artifacts, proof, token, permission, vault, caller_sink))

    # Then no final capability or result artifact was consumed or written.
    assert not token.journal_path.exists()
    assert not vault._read
    assert not caller_sink.output_path.exists()


@pytest.mark.skipif(os.name != "posix", reason="final evaluator launches require POSIX directory-FD pinning")
def test_final_evaluator_rejects_forged_token_before_vault_or_result_write(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Given a launcher-issued sink bound to its original campaign token.
    artifacts, proof, token, permission, vault, launch = _launch(tmp_path, monkeypatch)
    forged_token = CampaignToken(token.identifier, tmp_path / "forged-token.json")

    # When an attacker substitutes a token with the same visible identifier.
    with pytest.raises(FinalProtocolError, match="sink capability"):
        evaluate_final(FinalEvaluation(artifacts, proof, forged_token, permission, vault, launch.sink))

    # Then neither token nor held-out vault nor destination is touched.
    assert not token.journal_path.exists()
    assert not forged_token.journal_path.exists()
    assert not vault._read
    assert not launch.sink.output_path.exists()


@pytest.mark.skipif(os.name != "posix", reason="final evaluator launches require POSIX directory-FD pinning")
def test_final_evaluator_rejects_copied_or_path_mutated_sink_before_vault_write(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Given a genuine launcher-issued result sink.
    artifacts, proof, token, permission, vault, launch = _launch(tmp_path, monkeypatch)
    copied_sink = replace(launch.sink)
    mutated_sink = replace(launch.sink, output_path=tmp_path / "mutated-result.json")

    # When a copied or destination-mutated capability is evaluated.
    for sink in (copied_sink, mutated_sink):
        with pytest.raises(FinalProtocolError, match="sink capability"):
            evaluate_final(FinalEvaluation(artifacts, proof, token, permission, vault, sink))

    # Then the original capability remains unused and the vault is unread.
    assert not token.journal_path.exists()
    assert not vault._read
    assert not launch.sink.output_path.exists()


@pytest.mark.skipif(os.name != "posix", reason="final evaluator launches require POSIX directory-FD pinning")
def test_final_evaluator_rejects_second_write_and_restart_before_consuming_new_inputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Given a completed final evaluation and its already-published destination.
    artifacts, proof, token, permission, vault, launch = _launch(tmp_path, monkeypatch)
    evaluate_final(FinalEvaluation(artifacts, proof, token, permission, vault, launch.sink))
    restart_token = CampaignToken("restart", tmp_path / "restart-token.json")
    restart_vault = ExternalVault(_vault_bytes(proof.digest, proof.hashes.source, proof.hashes.environment))
    restart_permission = _permission(tmp_path, monkeypatch, restart_token, proof, launch.sink.output_path)
    restart_launch = launch_final_evaluator(FinalEvaluatorLaunchRequest(restart_permission, restart_token, proof, launch.sink.output_path))

    # When the same sink or a restarted evaluator targets the published path.
    with pytest.raises(FinalProtocolError, match="sink capability"):
        evaluate_final(FinalEvaluation(artifacts, proof, token, permission, vault, launch.sink))
    with pytest.raises(FinalProtocolError, match="write-once"):
        evaluate_final(FinalEvaluation(artifacts, proof, restart_token, permission, restart_vault, restart_launch.sink))

    # Then the restart cannot consume its campaign or vault.
    assert not restart_token.journal_path.exists()
    assert not restart_vault._read


@pytest.mark.skipif(os.name != "posix", reason="directory-descriptor safety requires POSIX dir_fd support")
def test_sink_ancestor_swap_cannot_redirect_an_authorized_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given a consumed result capability for a directory an attacker can rename.
    artifacts = _artifacts(tmp_path)
    proof = freeze_portfolio(artifacts)
    parent = tmp_path / "owned"
    parent.mkdir()
    token = CampaignToken("swap", tmp_path / "swap-token.json")
    permission = _permission(tmp_path, monkeypatch, token, proof, parent / "result.json")
    launch = launch_final_evaluator(FinalEvaluatorLaunchRequest(permission, token, proof, parent / "result.json"))
    vault = ExternalVault(_vault_bytes(proof.digest, proof.hashes.source, proof.hashes.environment))
    evaluation = FinalEvaluation(artifacts, proof, token, permission, vault, launch.sink)
    sdpa_capability.consume_sink_capability(evaluation)
    redirected = tmp_path / "redirected"
    redirected.mkdir()
    parent.rename(tmp_path / "moved")
    parent.symlink_to(redirected, target_is_directory=True)

    # When the final writer runs after the ancestor swap.
    # Then its directory handle keeps the result out of the redirected path.
    sdpa_capability.write_final_result(launch.sink, b"sealed\n")
    assert (tmp_path / "moved" / "result.json").read_bytes() == b"sealed\n"
    assert not (redirected / "result.json").exists()


@pytest.mark.skipif(os.name == "posix", reason="POSIX uses directory descriptor pinning")
def test_non_posix_final_launch_is_denied(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Given the Windows fallback with an attacker-controlled ancestor replacement.
    artifacts = _artifacts(tmp_path)
    proof = freeze_portfolio(artifacts)
    parent = tmp_path / "owned"
    parent.mkdir()
    token = CampaignToken("swap", tmp_path / "swap-token.json")
    permission = _permission(tmp_path, monkeypatch, token, proof, parent / "result.json")
    with pytest.raises(FinalProtocolError, match="POSIX directory descriptor"):
        launch_final_evaluator(FinalEvaluatorLaunchRequest(permission, token, proof, parent / "result.json"))
