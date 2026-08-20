from __future__ import annotations

import hashlib
import json
from pathlib import Path

from opop.gpu.experiments.task21 import root_task21_evidence_path, selected_policy_receipt_bytes


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    project = Path(__file__).resolve().parents[2]
    workspace = project.parent
    task21 = root_task21_evidence_path()
    receipt = project / "src" / "opop" / "gpu" / "experiments" / "task21_outer_receipt.json"
    receipt.write_bytes(selected_policy_receipt_bytes(task21.read_bytes()))
    sources = (
        project / "configs" / "gpu" / "ablations-v1.yaml",
        project / "scripts" / "gpu" / "task17_campaign_driver.py",
        project / "scripts" / "gpu" / "task22_campaign_driver.py",
        project / "scripts" / "gpu" / "task22_evidence.py",
        project / "src" / "opop" / "gpu" / "experiments" / "audit.py",
        project / "src" / "opop" / "gpu" / "experiments" / "freeze.py",
        project / "src" / "opop" / "gpu" / "experiments" / "task21.py",
        project / "src" / "opop" / "gpu" / "search" / "replay.py",
        project / "tests" / "gpu" / "experiments" / "test_task22.py",
        workspace / ".omo" / "evidence" / "opop-gpu-program-optimizer" / "task-17-opop-gpu-program-optimizer.json",
        task21,
        receipt,
    )
    hashes = {path.relative_to(workspace).as_posix(): _sha256(path) for path in sources}
    evidence = {
        "schema": "opop.task22.evidence.v2",
        "task": "22",
        "status": "implementation_confirmed_synthetic_tuning_freeze_external_gpu_runtime_blocker",
        "eligible": "[~]",
        "configured_matrix": {"dimensions": "7x3x1x1=21", "methods": 7, "seeds": 3, "fixture_families": 1, "architectures": 1, "receipts": 21},
        "hostile_test_matrix": {"dimensions": "7x3x2x2=84", "methods": 7, "seeds": 3, "fixture_families": 2, "architectures": 2, "receipts": 84},
        "component_trace": "Task17 orchestration component traces were exercised with the synthetic evaluator; they are not traces of real GPU components.",
        "limitations": "No real tuned or frozen GPU portfolios exist. Novelty is unresolved. External GPU runtime remains blocked.",
        "task21_bridge": {"authoritative_evidence": task21.relative_to(workspace).as_posix(), "authoritative_evidence_sha256": _sha256(task21), "selected_policy_receipt": receipt.relative_to(workspace).as_posix(), "selected_policy_receipt_sha256": _sha256(receipt)},
        "source_sha256": hashes,
    }
    output = workspace / ".omo" / "evidence" / "opop-gpu-program-optimizer" / "task-22-opop-gpu-program-optimizer.json"
    output.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
