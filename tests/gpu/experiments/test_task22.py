from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path

import pytest

from opop.gpu.experiments.audit import audit_freeze
from opop.gpu.experiments.campaign import run_campaign
from opop.gpu.experiments.domain import Method
from opop.gpu.experiments.task21 import Task21EvidenceError
from opop.gpu.search.domain import Architecture, OperationFamily
from opop.gpu.experiments.freeze import freeze_campaign
from opop.gpu.experiments.freeze import FrozenCampaign
from opop.gpu.experiments.methods import StrategySpy, strategy_for
from opop.gpu.experiments.cli import main
from opop.gpu.experiments.domain import ConfigError, load_config, run_campaigns
from opop.gpu.experiments.novelty import (
    BaselineCell,
    CellStatus,
    FinalResults,
    NoveltyVerdict,
    PriorArtStatus,
    evaluate_novelty,
    load_novelty_summary,
    novelty_summary_bytes,
)


def _refresh_manifest(frozen: FrozenCampaign) -> FrozenCampaign:
    manifest = frozen.root / "freeze-manifest.json"
    manifest.chmod(0o600)
    value = json.loads(manifest.read_text(encoding="utf-8"))
    for relative in value["files"]:
        path = frozen.root / relative
        value["files"][relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8")
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    sidecar = frozen.root / "freeze-manifest.sha256"
    sidecar.chmod(0o600)
    sidecar.write_text(digest + "\n", encoding="ascii")
    return FrozenCampaign(frozen.root, digest)


def _results(
    *,
    prior_art: PriorArtStatus = PriorArtStatus.COMPLETE_NO_DISTINCTION,
    full: CellStatus = CellStatus.COMPLETE,
    baseline: CellStatus = CellStatus.COMPLETE,
    lcb: float = 1.0,
    environment_invalid: bool = False,
    inconclusive: bool = False,
) -> FinalResults:
    return FinalResults(
        prior_art=prior_art,
        full_method=full,
        baselines=tuple(BaselineCell(method, baseline, lcb) for method in Method if method is not Method.FULL_AUTORESEARCH),
        environment_invalid=environment_invalid,
        inconclusive=inconclusive,
    )


@pytest.mark.parametrize(
    ("results", "expected"),
    (
        (_results(full=CellStatus.FAILED), NoveltyVerdict.NOT_SUPPORTED),
        (_results(prior_art=PriorArtStatus.POSITIVE_NO_DISTINCTION), NoveltyVerdict.NOT_SUPPORTED),
        (_results(prior_art=PriorArtStatus.INCOMPLETE), NoveltyVerdict.UNRESOLVED),
        (_results(baseline=CellStatus.MISSING), NoveltyVerdict.UNRESOLVED),
        (_results(baseline=CellStatus.FAILED), NoveltyVerdict.UNRESOLVED),
        (_results(baseline=CellStatus.COMPLETE, lcb=0.0), NoveltyVerdict.UNRESOLVED),
        (replace(_results(), baselines=_results().baselines[:-1]), NoveltyVerdict.UNRESOLVED),
        (_results(environment_invalid=True), NoveltyVerdict.UNRESOLVED),
        (_results(inconclusive=True), NoveltyVerdict.UNRESOLVED),
        (_results(lcb=0.000_001), NoveltyVerdict.SUPPORTED),
        (_results(lcb=0.0), NoveltyVerdict.UNRESOLVED),
        (_results(lcb=-0.000_001), NoveltyVerdict.NOT_SUPPORTED),
    ),
)
def test_novelty_when_each_precedence_boundary_then_exact_verdict(results: FinalResults, expected: NoveltyVerdict) -> None:
    # Given
    # When
    actual = evaluate_novelty(results)
    # Then
    assert actual is expected


@pytest.mark.parametrize("lcb", (float("nan"), float("inf"), float("-inf")))
def test_novelty_when_baseline_lcb_nonfinite_then_rejects(lcb: float) -> None:
    # Given / When / Then
    with pytest.raises(ValueError):
        _results(lcb=lcb)


def test_novelty_when_missing_final_results_then_unresolved() -> None:
    # Given / When
    actual = evaluate_novelty(None)
    # Then
    assert actual is NoveltyVerdict.UNRESOLVED


def test_novelty_summary_when_input_or_verdict_tampered_then_rejects() -> None:
    # Given
    encoded = novelty_summary_bytes(_results())
    value = json.loads(encoded)
    value["verdict"] = NoveltyVerdict.NOT_SUPPORTED.value
    tampered_verdict = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8") + b"\n"
    value = json.loads(encoded)
    value["final_results"]["baselines"][0]["lcb"] = -1.0
    tampered_input = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8") + b"\n"
    # When / Then
    with pytest.raises(ValueError):
        load_novelty_summary(tampered_verdict)
    with pytest.raises(ValueError):
        load_novelty_summary(tampered_input)


def test_config_when_unknown_key_then_rejected(tmp_path: Path) -> None:
    # Given
    path = tmp_path / "bad.yaml"
    path.write_text('{"methods":["full_autoresearch"],"unknown":true}\n', encoding="utf-8")
    # When / Then
    with pytest.raises(ConfigError):
        load_config(path)


def test_config_when_final_records_declared_then_rejected(tmp_path: Path) -> None:
    path = tmp_path / "final.yaml"
    path.write_text(json.dumps({"methods": [method.value for method in Method], "seeds": [17, 29, 43], "fixture_families": ["fixture"], "architectures": ["synthetic"], "task17_budgets": [192, 96, 48, 24, 8, 3600], "tuning_manifest": {"suite": "tuning", "public_hash": "0" * 64, "final_records_included": True}}) + "\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(path)


def test_strategies_when_all_methods_then_distinct_component_calls() -> None:
    # Given
    seen: set[tuple[str, ...]] = set()
    # When
    for method in Method:
        spy = StrategySpy()
        strategy_for(method).run(spy)
        seen.add(tuple(spy.calls))
    # Then
    assert len(seen) == len(Method)


def test_campaign_when_two_families_and_architectures_then_runs_exact_matrix(tmp_path: Path) -> None:
    # Given
    config = load_config(_configured_campaign(tmp_path, ("matmul", "attention"), ("h100", "h200")))
    # When
    receipts = run_campaigns(config)
    # Then
    assert len(receipts) == 84
    assert all(receipt.entitlements == (192, 96, 48, 24, 8, 3600) for receipt in receipts)
    assert all(receipt.replay_hash for receipt in receipts)
    assert all(receipt.proposal_count == receipt.counters.proposals for receipt in receipts)
    assert all(receipt.unused[0] == 192 - receipt.counters.proposals for receipt in receipts)
    assert len({receipt.component_trace for receipt in receipts if receipt.seed == 17 and receipt.operation_family == "matmul" and receipt.architecture == "h100"}) == len(Method)
    assert all("evaluator.evaluate" in receipt.component_trace for receipt in receipts)
    assert any(receipt.failures for receipt in receipts)
    assert all(receipt.task21_receipt_hash for receipt in receipts if receipt.method is Method.FULL_AUTORESEARCH)


def test_campaign_when_task21_evidence_is_tampered_then_rejects(tmp_path: Path) -> None:
    # Given
    config = load_config(_configured_campaign(tmp_path, ("matmul",), ("h100",)))
    evidence = tmp_path / "task21.json"
    evidence.write_text('{"schema":"opop.task21.outer-receipt.v1","scope":{},"selected_policy":"tampered"}\n', encoding="utf-8")
    # When / Then
    with pytest.raises(Task21EvidenceError):
        run_campaign(replace(config, task21_evidence_path=evidence), Method.FULL_AUTORESEARCH, 17, OperationFamily.MATMUL, Architecture.H100, tmp_path / "run")


def test_campaign_when_numerical_only_then_evaluator_simulates_oom(tmp_path: Path) -> None:
    # Given — NUMERICAL_ONLY bypasses analytical feasibility gate, so the
    # evaluator is the only safety net against oversized candidates.
    config = load_config(_configured_campaign(tmp_path, ("matmul",), ("h100",)))
    # When
    receipt = run_campaign(config, Method.NUMERICAL_ONLY, 17, OperationFamily.MATMUL, Architecture.H100, tmp_path / "run")
    # Then — the production evaluator must simulate OOM for candidates that
    # exceed the VRAM ceiling, exercising the Iter 13-14 safety net.
    assert "oom" in receipt.failures


def _configured_campaign(tmp_path: Path, families: tuple[str, ...], architectures: tuple[str, ...]) -> Path:
    path = tmp_path / "task22.yaml"
    path.write_text(json.dumps({"methods": [method.value for method in Method], "seeds": [17, 29, 43], "fixture_families": families, "architectures": architectures, "task17_budgets": [192, 96, 48, 24, 8, 3600], "tuning_manifest": {"suite": "tuning", "public_hash": "0" * 64, "final_records_included": False}}) + "\n", encoding="utf-8")
    return path


def test_freeze_when_complete_then_audit_and_no_overwrite(tmp_path: Path) -> None:
    # Given
    frozen = freeze_campaign(run_campaigns(), tmp_path / "freeze")
    # When
    report = audit_freeze(frozen)
    # Then
    assert report.valid
    with pytest.raises(FileExistsError):
        freeze_campaign(run_campaigns(), tmp_path / "freeze")


def test_freeze_when_final_results_absent_then_records_unresolved_novelty_summary(tmp_path: Path) -> None:
    # Given
    frozen = freeze_campaign(run_campaigns(), tmp_path / "freeze")
    # When
    summary = json.loads((frozen.root / "closure" / "novelty-summary.json").read_text(encoding="utf-8"))
    # Then
    assert summary == {"final_results": None, "final_results_sha256": None, "schema": "opop.task22.novelty-summary.v1", "verdict": "unresolved"}
    assert audit_freeze(frozen).valid


def test_audit_when_novelty_verdict_is_self_consistently_tampered_then_rejects(tmp_path: Path) -> None:
    # Given
    frozen = freeze_campaign(run_campaigns(), tmp_path / "freeze")
    summary = frozen.root / "closure" / "novelty-summary.json"
    summary.chmod(0o600)
    value = json.loads(summary.read_text(encoding="utf-8"))
    value["verdict"] = "supported"
    summary.write_text(json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8")
    manifest = frozen.root / "freeze-manifest.json"
    manifest.chmod(0o600)
    value = json.loads(manifest.read_text(encoding="utf-8"))
    value["files"][summary.relative_to(frozen.root).as_posix()] = hashlib.sha256(summary.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8")
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    sidecar = frozen.root / "freeze-manifest.sha256"
    sidecar.chmod(0o600)
    sidecar.write_text(digest + "\n", encoding="ascii")
    # When
    report = audit_freeze(FrozenCampaign(frozen.root, digest))
    # Then
    assert not report.valid


def test_freeze_when_campaign_artifacts_are_present_then_copies_safe_closure_and_chronology(tmp_path: Path) -> None:
    # Given
    config = load_config(_configured_campaign(tmp_path, ("matmul",), ("h100",)))
    receipts = run_campaigns(config)
    # When
    frozen = freeze_campaign(receipts, tmp_path / "freeze", config)
    manifest = json.loads((frozen.root / "freeze-manifest.json").read_text(encoding="utf-8"))
    receipt = json.loads(next((frozen.root / "receipts").rglob("*.json")).read_text(encoding="utf-8"))
    chronology = [json.loads(line)["event"] for line in (frozen.root / "chronology.jsonl").read_text(encoding="utf-8").splitlines()]
    # Then
    assert all(not Path(path).is_absolute() and ".." not in Path(path).parts for path in manifest["files"])
    assert receipt["journal_path"].startswith("campaigns/")
    assert (frozen.root / receipt["journal_path"]).is_file()
    assert (frozen.root / "closure" / "task21-authoritative-evidence.json").is_file()
    assert any(path.startswith("campaigns/") and "/objects/" in path for path in manifest["files"])
    assert chronology[0] == "TuningStarted"
    assert chronology[-1] == "FreezeFinalized"
    assert audit_freeze(frozen).valid


def test_audit_when_authoritative_task21_evidence_is_self_consistently_tampered_then_rejects(tmp_path: Path) -> None:
    frozen = freeze_campaign(run_campaigns(), tmp_path / "freeze")
    evidence = frozen.root / "closure" / "task21-authoritative-evidence.json"
    evidence.chmod(0o600)
    value = json.loads(evidence.read_text(encoding="utf-8"))
    value["status"] = "tampered"
    evidence.write_text(json.dumps(value, sort_keys=True) + "\n", encoding="utf-8")
    report = audit_freeze(_refresh_manifest(frozen))
    assert not report.valid
    assert report.reason == "Task21 evidence drift"


def test_audit_when_task21_selected_policy_receipt_is_self_consistently_tampered_then_rejects(tmp_path: Path) -> None:
    frozen = freeze_campaign(run_campaigns(), tmp_path / "freeze")
    receipt = frozen.root / "closure" / "task21_outer_receipt.json"
    receipt.chmod(0o600)
    value = json.loads(receipt.read_text(encoding="utf-8"))
    value["selected_policy"] = "tampered-policy"
    receipt.write_text(json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8")
    report = audit_freeze(_refresh_manifest(frozen))
    assert not report.valid
    assert report.reason == "Task21 evidence drift"


def test_task22_root_evidence_when_regenerated_then_hashes_current_freeze_source() -> None:
    root = Path(__file__).resolve().parents[4]
    evidence = json.loads((root / ".omo" / "evidence" / "opop-gpu-program-optimizer" / "task-22-opop-gpu-program-optimizer.json").read_text(encoding="utf-8"))
    freeze = root / "BEAM-opop" / "src" / "opop" / "gpu" / "experiments" / "freeze.py"
    assert evidence["source_sha256"]["BEAM-opop/src/opop/gpu/experiments/freeze.py"] == hashlib.sha256(freeze.read_bytes()).hexdigest()


def test_audit_when_receipt_mutated_then_rejects(tmp_path: Path) -> None:
    # Given
    frozen = freeze_campaign(run_campaigns(), tmp_path / "freeze")
    receipt = next((tmp_path / "freeze" / "receipts").rglob("*.json"))
    receipt.chmod(0o600)
    receipt.write_text("{}\n", encoding="utf-8")
    # When
    report = audit_freeze(frozen)
    # Then
    assert not report.valid


def test_audit_when_receipt_and_manifest_are_self_consistently_tampered_then_rejects_replay(tmp_path: Path) -> None:
    # Given
    config = load_config(_configured_campaign(tmp_path, ("matmul",), ("h100",)))
    frozen = freeze_campaign(run_campaigns(config), tmp_path / "freeze", config)
    receipt = next((frozen.root / "receipts").rglob("*.json"))
    receipt.chmod(0o600)
    value = json.loads(receipt.read_text(encoding="utf-8"))
    value["replay_hash"] = "0" * 64
    receipt.write_text(json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8")
    manifest = frozen.root / "freeze-manifest.json"
    manifest.chmod(0o600)
    value = json.loads(manifest.read_text(encoding="utf-8"))
    value["files"][receipt.relative_to(frozen.root).as_posix()] = hashlib.sha256(receipt.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8")
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    sidecar = frozen.root / "freeze-manifest.sha256"
    sidecar.chmod(0o600)
    sidecar.write_text(digest + "\n", encoding="ascii")
    # When
    report = audit_freeze(FrozenCampaign(frozen.root, digest))
    # Then
    assert not report.valid


def test_cli_when_run_freeze_audit_then_succeeds(tmp_path: Path) -> None:
    # Given
    output = tmp_path / "freeze"
    # When / Then
    assert main(["run", "--synthetic", "--budget-equal", "--out", str(output)]) == 0
    assert main(["audit", "--freeze", str(output)]) == 0
