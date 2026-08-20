from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from opop.gpu.campaign import (
    CampaignRequest,
    DescriptorAvailability,
    ExternalDescriptors,
    _descriptor,
    preflight,
)
from opop.gpu import campaign


def _request(tmp_path: Path) -> CampaignRequest:
    return CampaignRequest(
        target="sm89",
        vault_manifest=tmp_path / "secret-vault.json",
        portfolios=tmp_path / "frozen-portfolios",
        laces=tmp_path / "laces.json",
        output=tmp_path / "out",
    )


def test_descriptor_when_raw_secret_or_malformed_text_then_rejects_without_retaining_value(
    monkeypatch,
) -> None:
    # Given opaque evaluator inputs, including a scanner sentinel.
    secret = "do-not-log-this-secret"
    for name in (
        "OPOP_EXTERNAL_EVALUATOR_LAUNCHER",
        "OPOP_EXTERNAL_EVALUATOR_SIGNING_KEY",
        "OPOP_EXTERNAL_EVALUATOR_ACTIVE_LOCK",
        "OPOP_EXTERNAL_EVALUATOR_SECRET_VAULT",
    ):
        monkeypatch.setenv(name, secret)

    # When the environment boundary parses descriptor availability.
    descriptors = ExternalDescriptors.from_environment()

    # Then only booleans or the typed enum are accepted beyond that boundary.
    assert descriptors == ExternalDescriptors.absent()
    assert _descriptor(True)
    assert not _descriptor(False)
    assert _descriptor(DescriptorAvailability.AVAILABLE)
    assert not _descriptor(DescriptorAvailability.UNAVAILABLE)


def test_preflight_when_external_descriptors_absent_then_waits_without_any_vault_path_operation(
    tmp_path: Path, monkeypatch
) -> None:
    # Given a requested campaign and spies for every vault-path filesystem operation.
    request = _request(tmp_path)
    observed: list[str] = []
    operations = ("exists", "stat", "read_bytes", "read_text", "open", "is_file", "is_dir", "iterdir", "glob", "rglob", "mkdir", "write_bytes", "write_text", "touch", "unlink")
    for operation in operations:
        original = getattr(Path, operation)

        def spy(path: Path, *args, _operation: str = operation, _original=original, **kwargs):
            if path == request.vault_manifest:
                observed.append(_operation)
            return _original(path, *args, **kwargs)

        monkeypatch.setattr(Path, operation, spy)

    # When evaluator descriptors are absent.
    report = preflight(request, ExternalDescriptors.absent())

    # Then external-input precedence wins before any vault access or campaign start.
    assert report.state == "awaiting_external_evaluator_inputs"
    assert not report.vault_io
    assert not report.campaign_started
    assert not report.promotion
    assert not report.retry_used
    assert report.parity is None
    assert report.novelty is None
    assert observed == []


def test_preflight_when_external_descriptors_present_but_local_capabilities_fail_then_inconclusive(
    tmp_path: Path, monkeypatch
) -> None:
    # Given complete injected evaluator availability and vault-path filesystem spies.
    request = _request(tmp_path)
    observed: list[str] = []
    for operation in ("exists", "stat", "read_bytes", "read_text", "open", "is_file", "is_dir", "iterdir", "glob", "rglob"):
        original = getattr(Path, operation)

        def spy(path: Path, *args, _operation: str = operation, _original=original, **kwargs):
            if path == request.vault_manifest:
                observed.append(_operation)
            return _original(path, *args, **kwargs)

        monkeypatch.setattr(Path, operation, spy)

    # When preflight checks the local campaign capability set.
    report = preflight(request, ExternalDescriptors.present())

    # Then it stops locally before unsealing or creating final rows.
    assert report.state == "inconclusive"
    assert not report.vault_io
    assert not report.campaign_started
    assert report.rows == 0
    assert report.parity is None
    assert report.novelty is None
    assert not report.retry_used
    assert observed == []


def test_preflight_when_authoritative_evidence_is_loaded_then_reports_status_digest_and_current_blockers(
    tmp_path: Path,
) -> None:
    # Given the authoritative Task2/7/12/13/14/19/22 evidence set.
    report = preflight(_request(tmp_path), ExternalDescriptors.present())
    root = Path(__file__).resolve().parents[3] / ".omo" / "evidence" / "opop-gpu-program-optimizer"
    capabilities = {capability.name: capability for capability in report.capabilities}

    # When the capability report is constructed.
    task2_bytes = (root / "task-2-opop-gpu-program-optimizer.json").read_bytes()
    task7_bytes = (root / "task-7-opop-gpu-program-optimizer.json").read_bytes()

    # Then it contains only canonical availability metadata and current blockers.
    assert capabilities["task2_environment"].evidence_status == "completed_with_compatibility_stop"
    assert capabilities["task2_environment"].evidence_sha256 == hashlib.sha256(task2_bytes).hexdigest()
    assert capabilities["task7_sandbox"].evidence_status == "implementation_confirmed_external_runtime_blocker"
    assert capabilities["task7_sandbox"].evidence_sha256 == hashlib.sha256(task7_bytes).hexdigest()
    assert capabilities["task12_verification"].evidence_status == "confirmed"
    assert capabilities["task13_triton"].evidence_status == "confirmed_emit_only_foundation"
    assert capabilities["task14_cuda"].evidence_status == "confirmed_emit_only_foundation"
    assert capabilities["task19_laces"].evidence_status == "implementation_confirmed_synthetic_protocol_external_vendor_and_gpu_blockers"
    assert capabilities["task22_portfolios"].evidence_status == "implementation_confirmed_synthetic_tuning_freeze_external_gpu_runtime_blocker"
    assert not capabilities["task2_environment"].available
    assert not capabilities["task7_sandbox"].available
    assert not capabilities["task13_triton"].available
    assert not capabilities["task14_cuda"].available
    assert not capabilities["task19_laces"].available
    assert not capabilities["task22_portfolios"].available
    assert capabilities["task2_environment"].detail == "compatibility_stop_missing_pinned_gpu_artifact_provenance"
    assert capabilities["task7_sandbox"].detail == "missing_authoritative_sandbox_evidence"
    assert capabilities["task13_triton"].detail == "emit_only_no_executable_sanitized_triton"
    assert capabilities["task14_cuda"].detail == "emit_only_no_executable_sanitized_cuda"
    assert capabilities["task19_laces"].detail == "external_vendor_bytes_and_real_gpu_unavailable"
    assert capabilities["task22_portfolios"].detail == "real_frozen_portfolios_and_external_gpu_unavailable"


def test_preflight_when_task7_runtime_blocker_evidence_is_valid_then_retains_its_status_and_digest(
    tmp_path: Path, monkeypatch
) -> None:
    # Given a retained Task7 implementation confirmation with an external-runtime blocker.
    evidence_root = tmp_path / "evidence"
    evidence_root.mkdir()
    payload = b'{"status":"implementation_confirmed_external_runtime_blocker"}'
    (evidence_root / "task-7-opop-gpu-program-optimizer.json").write_bytes(payload)
    monkeypatch.setattr(campaign, "_EVIDENCE_DIRECTORY", evidence_root)

    # When campaign preflight reads the authoritative evidence boundary.
    report = preflight(_request(tmp_path), ExternalDescriptors.present())
    task7 = next(capability for capability in report.capabilities if capability.name == "task7_sandbox")

    # Then valid blocker evidence is retained without falsely granting unavailable runtime capability.
    assert task7.evidence_status == "implementation_confirmed_external_runtime_blocker"
    assert task7.evidence_sha256 == hashlib.sha256(payload).hexdigest()
    assert not task7.available


@pytest.mark.parametrize("payload", (None, b"{}"))
def test_preflight_when_task7_evidence_is_absent_or_tampered_then_rejects_it(
    tmp_path: Path, monkeypatch, payload: bytes | None
) -> None:
    # Given an isolated evidence directory with no Task7 evidence or a malformed document.
    evidence_root = tmp_path / "evidence"
    evidence_root.mkdir()
    path = evidence_root / "task-7-opop-gpu-program-optimizer.json"
    if payload is not None:
        path.write_bytes(payload)
    monkeypatch.setattr(campaign, "_EVIDENCE_DIRECTORY", evidence_root)

    # When campaign preflight reads the Task7 evidence boundary.
    report = preflight(_request(tmp_path), ExternalDescriptors.present())
    task7 = next(capability for capability in report.capabilities if capability.name == "task7_sandbox")

    # Then no absent or tampered evidence can become a valid sandbox capability.
    assert task7.evidence_status in {"missing_or_malformed", "missing_status"}
    assert task7.evidence_sha256 is None
    assert not task7.available


def test_cli_when_external_descriptors_absent_then_writes_canonical_capability_evidence(
    tmp_path: Path, capsys
) -> None:
    # Given the exact final-campaign command arguments.
    from opop.gpu.campaign import main

    request = _request(tmp_path)

    # When the expected external evaluator inputs have not been supplied.
    exit_code = main(
        [
            "evaluate-frozen",
            "--target",
            request.target,
            "--vault-manifest",
            str(request.vault_manifest),
            "--portfolios",
            str(request.portfolios),
            "--laces",
            str(request.laces),
            "--out",
            str(request.output),
        ]
    )

    # Then expected terminal workflow state exits cleanly with no campaign artifacts.
    payload = json.loads(capsys.readouterr().out)
    evidence = json.loads((request.output / "task-23-capability-report.json").read_text(encoding="utf-8"))
    assert exit_code == 0
    assert payload["state"] == "awaiting_external_evaluator_inputs"
    assert payload["vault_io"] is False
    assert evidence == payload
    assert evidence["rows"] == 0
    assert evidence["retry_used"] is False
    assert not (request.output / "raw").exists()
    assert not (request.output / "campaign.jsonl").exists()


def test_cli_when_descriptor_is_malformed_then_hides_secret_and_preserves_waiting_precedence(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    # Given a malformed external descriptor containing a scanner sentinel.
    from opop.gpu.campaign import main

    request = _request(tmp_path)
    secret = "do-not-log-this-secret"
    monkeypatch.setenv("OPOP_EXTERNAL_EVALUATOR_LAUNCHER", secret)
    monkeypatch.setenv("OPOP_EXTERNAL_EVALUATOR_SIGNING_KEY", secret)
    monkeypatch.setenv("OPOP_EXTERNAL_EVALUATOR_ACTIVE_LOCK", secret)
    monkeypatch.setenv("OPOP_EXTERNAL_EVALUATOR_SECRET_VAULT", f" {secret}")

    # When the command parses its opaque evaluator descriptors.
    assert main(["evaluate-frozen", "--target", "sm89", "--vault-manifest", str(request.vault_manifest), "--portfolios", str(request.portfolios), "--laces", str(request.laces), "--out", str(request.output)]) == 0

    # Then malformed input waits safely and the secret never enters evidence or stdout.
    output = capsys.readouterr().out
    assert json.loads(output)["state"] == "awaiting_external_evaluator_inputs"
    assert secret not in output
    assert secret not in (request.output / "task-23-capability-report.json").read_text(encoding="utf-8")
