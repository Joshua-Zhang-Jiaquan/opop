from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path


REPO = Path(__file__).resolve().parents[2]
MAKE_REPORT = REPO / "scripts" / "gpu" / "make_report.py"
CLAIMS_AUDIT = REPO / "scripts" / "gpu" / "claims_audit.py"
SCOPE_AUDIT = REPO / "scripts" / "gpu" / "audit_scope.py"


def _run(script: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(script), *arguments],
        cwd=REPO,
        check=False,
        capture_output=True,
        text=True,
    )


def _write_evidence(directory: Path, task: int) -> None:
    payload: dict[str, object] = {
        "schema": "opop.task-evidence.v1",
        "task": str(task),
        "status": "confirmed",
        "commands": [],
    }
    if task == 1:
        payload["status"] = "completed_with_preexisting_failures"
        payload["commands"] = [{"command": "pytest", "exit_code": 3, "result": "preexisting"}]
        payload["baseline"] = {"verify": {"preserved": True, "status": "preserved"}}
    if task == 19:
        payload["status"] = "implementation_confirmed_synthetic_protocol_external_vendor_and_gpu_blockers"
    if task == 20:
        payload["status"] = "confirmed_protocol_only_no_real_vault"
    if task == 22:
        payload["status"] = "implementation_confirmed_synthetic_tuning_freeze_external_gpu_runtime_blocker"
        payload["limitations"] = "Novelty is unresolved."
    if task == 23:
        payload["status"] = "awaiting_external_evaluator_inputs"
    if task in {25, 26}:
        payload["status"] = "not_configured"
        payload["profiles"] = {
            "H100": {"state": "not_configured", "confirmation_received": False, "submitted": False},
            "H200": {"state": "not_configured", "confirmation_received": False, "submitted": False},
        }
    path = directory / f"task-{task}-opop-gpu-program-optimizer.json"
    path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")


def _complete_artifacts(directory: Path) -> None:
    for task in range(1, 27):
        _write_evidence(directory, task)


def test_report_when_complete_evidence_then_audit_reproduces_ledger(tmp_path: Path) -> None:
    # Given a complete, schema-valid evidence index with a retained failed command.
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    _complete_artifacts(artifacts)
    output = tmp_path / "report"

    # When the final report is generated and independently audited.
    generated = _run(MAKE_REPORT, "--artifacts", str(artifacts), "--out", str(output))
    audited = _run(CLAIMS_AUDIT, str(output))

    # Then canonical report, ledger, hashes, and truthful blocked states are retained.
    assert generated.returncode == 0, generated.stderr
    assert audited.returncode == 0, audited.stdout + audited.stderr
    report = json.loads((output / "final-report.json").read_text(encoding="utf-8"))
    assert len(report["evidence_index"]) == 26
    assert report["qz_profiles"] == {"H100": "not_configured", "H200": "not_configured"}
    assert report["failed_commands"] == [{"task": "1", "command": "pytest", "exit_code": 3, "result": "preexisting"}]
    assert report["states"]["sm89"] == "awaiting_external_evaluator_inputs"
    ledger = json.loads((output / "claim-ledger.json").read_text(encoding="utf-8"))
    assert all(entry["evidence_sha256"] for entry in ledger["entries"])
    assert all(entry["json_pointer"].startswith("/") for entry in ledger["entries"])


def test_report_when_authoritative_directory_includes_task27_then_excludes_it_from_report(
    tmp_path: Path,
) -> None:
    # Given complete Task 1-26 evidence plus Task 27's own authoritative record.
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    _complete_artifacts(artifacts)
    _write_evidence(artifacts, 27)
    output = tmp_path / "report"

    # When Task27 generates and audits the final report from that directory.
    generated = _run(MAKE_REPORT, "--artifacts", str(artifacts), "--out", str(output))
    audited = _run(CLAIMS_AUDIT, str(output))

    # Then Task27 is accepted as authoritative metadata, not report input evidence.
    assert generated.returncode == 0, generated.stderr
    assert audited.returncode == 0, audited.stdout + audited.stderr
    report = json.loads((output / "final-report.json").read_text(encoding="utf-8"))
    assert [entry["task"] for entry in report["evidence_index"]] == [str(task) for task in range(1, 27)]


def test_report_when_evidence_task_exceeds_task27_then_rejects(tmp_path: Path) -> None:
    # Given complete evidence with a task identifier outside the authoritative range.
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    _complete_artifacts(artifacts)
    _write_evidence(artifacts, 28)

    # When report generation is attempted.
    result = _run(MAKE_REPORT, "--artifacts", str(artifacts), "--out", str(tmp_path / "report"))

    # Then the unknown evidence fails closed.
    assert result.returncode != 0
    assert "unknown task evidence" in result.stderr


def test_report_when_required_task_missing_then_generator_rejects(tmp_path: Path) -> None:
    # Given an otherwise complete index with Task 7 absent.
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    _complete_artifacts(artifacts)
    (artifacts / "task-7-opop-gpu-program-optimizer.json").unlink()

    # When generation is attempted.
    result = _run(MAKE_REPORT, "--artifacts", str(artifacts), "--out", str(tmp_path / "report"))

    # Then it fails closed instead of trusting prose or partial evidence.
    assert result.returncode != 0
    assert "missing task evidence: 7" in result.stderr


def test_report_when_noncritical_evidence_has_no_status_then_retains_unknown_state(tmp_path: Path) -> None:
    # Given complete evidence where a non-reporting task has no declared status.
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    _complete_artifacts(artifacts)
    task = artifacts / "task-5-opop-gpu-program-optimizer.json"
    payload = json.loads(task.read_text(encoding="utf-8"))
    del payload["status"]
    task.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    legacy_task = artifacts / "task-8-opop-gpu-program-optimizer.json"
    legacy_payload = json.loads(legacy_task.read_text(encoding="utf-8"))
    del legacy_payload["schema"]
    legacy_task.write_text(json.dumps(legacy_payload, sort_keys=True), encoding="utf-8")
    failed_task = artifacts / "task-4-opop-gpu-program-optimizer.json"
    failed_payload = json.loads(failed_task.read_text(encoding="utf-8"))
    failed_payload["commands"] = [{"command": "manual-probe", "exit_code": 1}]
    failed_task.write_text(json.dumps(failed_payload, sort_keys=True), encoding="utf-8")
    output = tmp_path / "report"

    # When Task27 generates the index.
    result = _run(MAKE_REPORT, "--artifacts", str(artifacts), "--out", str(output))

    # Then legacy omissions are retained instead of being promoted or rejected.
    assert result.returncode == 0, result.stderr
    report = json.loads((output / "final-report.json").read_text(encoding="utf-8"))
    assert report["evidence_index"][4]["status"] == "status_not_recorded"
    assert report["failed_commands"][1]["result"] == "result_not_recorded"


def test_claim_audit_when_parity_sentence_injected_then_rejects(tmp_path: Path) -> None:
    # Given a generated report with an evidence-bound ledger.
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    _complete_artifacts(artifacts)
    output = tmp_path / "report"
    assert _run(MAKE_REPORT, "--artifacts", str(artifacts), "--out", str(output)).returncode == 0

    # When an unsupported parity claim is appended to the Markdown report.
    markdown = output / "final-report.md"
    markdown.write_text(markdown.read_text(encoding="utf-8") + "\nSM89 parity passed.\n", encoding="utf-8")

    # Then the audit rejects the unledgered and scientifically unsupported sentence.
    result = _run(CLAIMS_AUDIT, str(output))
    assert result.returncode != 0
    assert "unledgered claim" in result.stdout


def test_claim_audit_when_machine_parity_injected_then_rejects(tmp_path: Path) -> None:
    # Given a generated report with evidence-bound machine-readable claims.
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    _complete_artifacts(artifacts)
    output = tmp_path / "report"
    assert _run(MAKE_REPORT, "--artifacts", str(artifacts), "--out", str(output)).returncode == 0

    # When an unsupported parity result is injected into the JSON report.
    report_path = output / "final-report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["architectures"]["sm89"]["parity"] = "established"
    report_path.write_text(json.dumps(report, sort_keys=True), encoding="utf-8")

    # Then the audit rejects the report because it cannot reproduce raw evidence.
    result = _run(CLAIMS_AUDIT, str(output))

    assert result.returncode != 0
    assert "report does not reproduce raw evidence" in result.stdout


def test_claim_audit_when_evidence_hash_altered_then_rejects(tmp_path: Path) -> None:
    # Given a generated report whose source evidence is subsequently altered.
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    _complete_artifacts(artifacts)
    output = tmp_path / "report"
    assert _run(MAKE_REPORT, "--artifacts", str(artifacts), "--out", str(output)).returncode == 0
    task = artifacts / "task-1-opop-gpu-program-optimizer.json"
    task.write_text(task.read_text(encoding="utf-8") + "\n", encoding="utf-8")

    # When the audit reparses evidence and the ledger.
    result = _run(CLAIMS_AUDIT, str(output))

    # Then the changed SHA-256 is detected.
    assert result.returncode != 0
    assert hashlib.sha256(task.read_bytes()).hexdigest() not in result.stdout
    assert "evidence hash mismatch" in result.stdout


def test_scope_audit_when_partial_truthful_evidence_then_approves_scope_not_parity(tmp_path: Path) -> None:
    # Given retained Task 1 baseline evidence and a complete truthful fixture index.
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    _complete_artifacts(artifacts)
    baseline = artifacts / "task-1-opop-gpu-program-optimizer.json"
    plan = tmp_path / "plan.md"
    plan.write_text("Task27 scope", encoding="utf-8")

    # When scope fidelity is audited without any promoted performance result.
    result = _run(SCOPE_AUDIT, "--baseline", str(baseline), "--artifacts", str(artifacts), "--plan", str(plan))

    # Then the audit approves the truthful scope while retaining scientific incompleteness.
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {"scope_fidelity": "approved", "scientific_parity": "not_established"}


def test_scope_audit_when_coip_baseline_manifest_then_approves_scope_not_parity(tmp_path: Path) -> None:
    # Given a preserved CO/IP snapshot in the verifier's manifest format.
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    _complete_artifacts(artifacts)
    baseline = tmp_path / "coip-baseline.json"
    baseline.write_text(
        json.dumps({"schema_version": 1, "dependency_lock": {"path": "requirements.txt"}}),
        encoding="utf-8",
    )
    plan = tmp_path / "plan.md"
    plan.write_text("Task27 scope", encoding="utf-8")

    # When the F4 baseline input uses the verifier manifest directly.
    result = _run(SCOPE_AUDIT, "--baseline", str(baseline), "--artifacts", str(artifacts), "--plan", str(plan))

    # Then scope approval does not require rewriting the baseline snapshot.
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {"scope_fidelity": "approved", "scientific_parity": "not_established"}
