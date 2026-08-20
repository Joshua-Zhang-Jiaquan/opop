from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

REPO = Path(__file__).resolve().parents[2]
GPU_BENCHMARKS = REPO / "benchmarks" / "gpu"
PROTOCOL_PATH = GPU_BENCHMARKS / "sdpa_protocol.py"
sys.path.insert(0, str(GPU_BENCHMARKS))


def _protocol() -> ModuleType:
    spec = importlib.util.spec_from_file_location("sdpa_protocol", PROTOCOL_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_public_module_has_no_final_record_derivation_api() -> None:
    # Given the public protocol module.
    protocol = _protocol()

    # When its callable surface is inspected.
    forbidden = {
        "generate_final_vault",
        "canonical_final_bytes",
        "_seed_records",
        "_tensor_records",
        "_case_record",
    }

    # Then no final-record or final-byte derivation path remains callable.
    assert forbidden.isdisjoint(vars(protocol))


def test_public_axes_enumerate_exactly_128_cases_per_architecture() -> None:
    # Given the intentionally public final axes.
    protocol = _protocol()

    # When each architecture enumerates its logical cases.
    suites = [protocol.enumerate_cases("final", architecture) for architecture in ("sm89", "sm90")]

    # Then public census and axes remain architecture-local and stable.
    assert [len(cases) for cases in suites] == [128, 128]
    assert all(len({case.case_id for case in cases}) == 128 for cases in suites)
    assert [case.axes for case in suites[0]] == [case.axes for case in suites[1]]


def test_tuning_and_final_shapes_are_disjoint() -> None:
    # Given the public tuning and final case enumerations.
    protocol = _protocol()
    tuning = protocol.enumerate_cases("tuning", "sm89")
    final = protocol.enumerate_cases("final", "sm89")

    # When their public shape census is compared.
    tuning_shapes = {(case.axes.batch, case.axes.seqlen) for case in tuning}
    final_shapes = {(case.axes.batch, case.axes.seqlen) for case in final}

    # Then the published suites remain disjoint.
    assert tuning_shapes == {(1, 256), (1, 1024), (2, 256), (2, 1024)}
    assert final_shapes == {(1, 128), (4, 512), (2, 2048), (1, 4096)}
    assert tuning_shapes.isdisjoint(final_shapes)


def test_public_protocol_preserves_scoring_contract_and_hash() -> None:
    # Given the committed protocol-only document.
    protocol = _protocol()
    path = GPU_BENCHMARKS / "sdpa-public-protocol-v1.json"
    payload = json.loads(path.read_text(encoding="utf-8"))

    # When its public scoring and timing contract is inspected.
    scoring = payload["scoring"]
    timing = payload["timing"]

    # Then public semantics remain stable without final records.
    assert payload["final_cases_per_architecture"] == 128
    assert (timing["warmups"], timing["paired_samples"]) == (10, 50)
    assert scoring["bootstrap_replicates"] == 10_000
    assert scoring["architecture_aggregation"] == "forbidden"
    lock = json.loads((GPU_BENCHMARKS / "sdpa-final-v1.lock.json").read_text(encoding="utf-8"))
    assert protocol.public_protocol_hash() == lock["public_protocol_sha256"]


def test_repository_lock_retires_compromised_v1_acceptance() -> None:
    # Given the repository-visible acceptance lock.
    lock = json.loads((GPU_BENCHMARKS / "sdpa-final-v1.lock.json").read_text(encoding="utf-8"))

    # When its acceptance state is inspected.
    # Then it cannot authorize the formerly reconstructable digest.
    assert lock["schema_version"] == 2
    assert lock["acceptance"] == "retired_compromised_public_derivation"
    assert lock["final_vault_sha256"] is None


def test_public_manifests_contain_protocol_only_without_vault_records() -> None:
    # Given every committed benchmark JSON artifact.
    public_files = sorted(GPU_BENCHMARKS.glob("*.json"))

    # When their top-level fields are inspected.
    payloads = [json.loads(path.read_text(encoding="utf-8")) for path in public_files]

    # Then none contains held-out records or a vault location.
    assert public_files
    assert all("cases" not in payload for payload in payloads)
    assert all("vault_path" not in payload for payload in payloads)
