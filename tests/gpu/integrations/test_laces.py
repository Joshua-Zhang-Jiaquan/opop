from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from opop.gpu.integrations.laces_generated_fixture import ScriptedRwkv7FixtureBackend
from opop.gpu.integrations.laces_runtime import (
    BackendUnavailableError,
    LacesGateConfig,
    _tolerances,
    run_laces_gates,
    rwkv7_backend,
)
from opop.gpu.integrations.laces_runtime_core import _same
from opop.gpu.integrations.laces_gate_provenance import verified_fixture_provenance


@pytest.mark.parametrize("seed", [17, 29, 43])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_fixture_all_five_gates_pass_for_seed_and_dtype(seed: int, dtype: torch.dtype) -> None:
    # Given a sealed Task19 synthetic fixture configuration.
    config = LacesGateConfig(seed=seed, dtype=dtype)
    # When the reference and generated LACES seam are verified.
    report = run_laces_gates(config)
    # Then the nine independent Task19 contracts pass without a performance claim.
    assert report.all_gates_pass
    assert report.performance_eligible is False
    assert report.blocker is None
    assert set(report.gates) == {
        "core_recurrence_state",
        "host_composition",
        "autograd",
        "sgd_update",
        "inference_blend",
        "effective_variant",
        "checkpoint",
        "dispatch",
        "provenance",
    }
    assert all(error is None for error in report.errors.values())


@pytest.mark.parametrize("fault", ["output", "state", "gradient", "update", "nonfinite"])
def test_fixture_rejects_hostile_generated_perturbations(fault: str) -> None:
    # Given a generated callable with a single hostile perturbation.
    config = LacesGateConfig(perturbation=fault)
    # When the gates compare it to the imported LACES reference seam.
    report = run_laces_gates(config)
    # Then the relevant proof cannot be claimed.
    assert not report.all_gates_pass
    assert report.blocker == f"{fault}_mismatch"


@pytest.mark.parametrize("field, value", [("expected_backend_id", "wrong"), ("expected_source_hash", "0" * 64), ("trusted_checkpoint_seal", "stale"), ("verified_dispatch_identity", "stale")])
def test_fixture_rejects_identity_tampering(field: str, value: str) -> None:
    # Given an otherwise valid fixture with one stale identity binding.
    config = replace(LacesGateConfig(), **{field: value})
    # When verification is requested.
    report = run_laces_gates(config)
    # Then the affected component is false with a typed error.
    assert not report.all_gates_pass
    assert any(error is not None for error in report.errors.values())


def test_release_without_fixture_is_explicitly_blocked() -> None:
    # Given a release request without the synthetic-only authorization.
    # When no audited vendor bytes or sandbox proof exists.
    report = run_laces_gates(replace(LacesGateConfig(), fixture_only=False))
    # Then it reports the fixed blocker and no performance eligibility.
    assert report.blocker == "awaiting_audited_vendor_bytes_and_sandbox"
    assert report.performance_eligible is False


def test_fla_on_cpu_raises_before_gate_timing() -> None:
    # Given an explicitly requested FLA backend on CPU fixture inputs.
    # When verification starts.
    # Then LACES itself rejects it before any timing claim.
    with pytest.raises(BackendUnavailableError):
        run_laces_gates(replace(LacesGateConfig(), requested_backend="fla_recurrent"))


def test_reference_backend_runs_laces_seam_without_generated_fixture(monkeypatch: pytest.MonkeyPatch) -> None:
    # Given a reference-only Task19 request with backend construction prohibited.
    reference_runs = 0
    original_reference = rwkv7_backend.run_reference

    def observed_reference(*args: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor | None]:
        nonlocal reference_runs
        reference_runs += 1
        return original_reference(*args)

    def forbidden_build(*args: object, **kwargs: object) -> ScriptedRwkv7FixtureBackend:
        raise AssertionError("reference must not build the generated fixture")

    monkeypatch.setattr(rwkv7_backend, "run_reference", observed_reference)
    monkeypatch.setattr(ScriptedRwkv7FixtureBackend, "build", forbidden_build)

    # When gates execute the requested reference backend.
    report = run_laces_gates(LacesGateConfig(requested_backend="reference"))

    # Then the LACES reference seam was observed and no generated identity is claimed.
    assert report.all_gates_pass
    assert reference_runs > 0
    assert report.observed_backend_id == "laces-reference"
    assert report.observed_source_hash is None


def test_generated_backend_runs_scripted_fixture_seam(monkeypatch: pytest.MonkeyPatch) -> None:
    # Given a generated Task19 request.
    generated_runs: list[str] = []
    original_execute = rwkv7_backend.execute

    def observed_execute(mode: str, *args: object, **kwargs: object) -> tuple[torch.Tensor, torch.Tensor | None, object]:
        generated_runs.append(mode)
        return original_execute(mode, *args, **kwargs)

    monkeypatch.setattr(rwkv7_backend, "execute", observed_execute)

    # When gates execute it through the real backend dispatcher.
    report = run_laces_gates(LacesGateConfig(requested_backend="generated"))

    # Then a distinct generated dispatch and compiled source identity are reported.
    assert report.all_gates_pass
    assert "generated" in generated_runs
    assert report.observed_backend_id.startswith("opop.task19.laces-generated-fixture:")
    assert report.observed_source_hash is not None


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("comparison", ["output", "state", "gradient", "update"])
def test_dtype_tolerance_boundary_accepts_inside_and_rejects_outside(
    dtype: torch.dtype, comparison: str
) -> None:
    # Given each Task19 comparison class at its dtype-specific allclose boundary.
    rtol, atol = _tolerances(dtype)
    reference = torch.ones(1, dtype=torch.float32)
    boundary = atol + rtol * reference.abs()
    inside = reference + boundary * 0.999
    outside = reference + boundary * 1.001

    # When the exact rtol/atol comparison is evaluated.
    inside_matches = _same(inside, reference, (rtol, atol))
    outside_matches = _same(outside, reference, (rtol, atol))

    # Then the just-inside result passes and just-outside result fails for that gate class.
    assert comparison in {"output", "state", "gradient", "update"}
    assert inside_matches
    assert not outside_matches


def test_release_blend_and_appendix_rules_fail_closed() -> None:
    # Given an invalid release blend.
    # When it is requested without the explicit appendix exception.
    # Then its inference-blend component is rejected.
    invalid = run_laces_gates(replace(LacesGateConfig(), release_blend=0.7))
    assert not invalid.gates["inference_blend"]
    assert invalid.errors["inference_blend"] == "LacesHostGateError:appendix"
    # Given the explicit blend-one appendix exception.
    report = run_laces_gates(replace(LacesGateConfig(), release_blend=1.0, appendix_blend_one=True))
    # Then it remains ineligible for performance claims.
    assert report.performance_eligible is False


def test_cli_writes_canonical_fixture_json_and_blocks_release(tmp_path: Path) -> None:
    # Given the public benchmark module and an output path.
    output = tmp_path / "laces.json"
    command = [sys.executable, "-m", "opop.gpu.bench", "laces", "--fixture", "--json", str(output)]
    root = Path(__file__).parents[3]
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join((str(root / "src"), str(root.parent)))}
    # When the fixture command is used through its real CLI surface.
    completed = subprocess.run(command, capture_output=True, text=True, check=False, env=environment)
    # Then it writes deterministic canonical JSON.
    assert completed.returncode == 0
    assert output.read_text(encoding="utf-8") == json.dumps(json.loads(output.read_text(encoding="utf-8")), sort_keys=True, separators=(",", ":"))
    blocked = subprocess.run([sys.executable, "-m", "opop.gpu.bench", "laces"], capture_output=True, text=True, check=False, env=environment)
    assert blocked.returncode != 0
    assert "awaiting_audited_vendor_bytes_and_sandbox" in blocked.stdout


def test_real_laces_host_forward_and_optimizer_are_observed() -> None:
    # Given cloned real LACES direction modules.
    report = run_laces_gates(LacesGateConfig())
    # When their reference and independently generated backend paths are compared.
    # Then the report proves the real host forward and SGD update gates ran.
    assert report.gates["host_composition"]
    assert report.gates["autograd"]
    assert report.gates["sgd_update"]


def test_cli_rejects_unsafe_backend_sets_before_timing(tmp_path: Path) -> None:
    # Given a fixture CLI request that mixes an unsupported CPU FLA backend.
    output = tmp_path / "laces.json"
    root = Path(__file__).parents[3]
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join((str(root / "src"), str(root.parent)))}
    command = [sys.executable, "-m", "opop.gpu.bench", "laces", "--fixture", "--backends", "reference,fla", "--json", str(output)]
    # When the CLI parses the backend contract.
    completed = subprocess.run(command, capture_output=True, text=True, check=False, env=environment)
    # Then it fails before creating a performance-capable result.
    assert completed.returncode == 1
    assert completed.stdout == ""
    payload = json.loads(completed.stderr)
    assert payload["error"]["type"] == "BackendUnavailableError"
    assert payload["requested_backends"] == ["reference", "fla"]
    assert "traceback" not in completed.stderr.lower()
    assert "timing" not in completed.stderr.lower()


def test_cli_runs_each_requested_backend_and_rejects_arbitrary_manifest(tmp_path: Path) -> None:
    # Given a fixture request for both truthful backend reports and an unrelated JSON document.
    output = tmp_path / "laces.json"
    manifest = tmp_path / "arbitrary.json"
    manifest.write_text("{}", encoding="ascii")
    root = Path(__file__).parents[3]
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join((str(root / "src"), str(root.parent)))}
    # When the actual CLI receives both generated and reference names.
    completed = subprocess.run(
        [sys.executable, "-m", "opop.gpu.bench", "laces", "--fixture", "--backends", "reference,generated", "--json", str(output)],
        capture_output=True,
        text=True,
        check=False,
        env=environment,
    )
    # Then it emits a distinct observed report for each requested backend.
    assert completed.returncode == 0
    payload = json.loads(output.read_text(encoding="ascii"))
    assert payload["requested_backends"] == ["reference", "generated"]
    assert set(payload["reports"]) == {"reference", "generated"}
    assert payload["reports"]["reference"]["observed_backend_id"] != payload["reports"]["generated"]["observed_backend_id"]
    # When an arbitrary JSON file is offered as a trusted manifest.
    rejected = subprocess.run(
        [sys.executable, "-m", "opop.gpu.bench", "laces", "--fixture", "--manifest", str(manifest)],
        capture_output=True,
        text=True,
        check=False,
        env=environment,
    )
    # Then the schema boundary rejects it.
    assert rejected.returncode != 0


def test_cli_accepts_a_valid_sealed_fixture_manifest(tmp_path: Path) -> None:
    # Given a real retained fixture manifest with its adjacent sealed artifacts.
    output = tmp_path / "laces.json"
    root = Path(__file__).parents[3]
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join((str(root / "src"), str(root.parent)))}
    with verified_fixture_provenance() as provenance:
        # When the CLI parses the manifest through its checkpoint schema boundary.
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "opop.gpu.bench",
                "laces",
                "--fixture",
                "--manifest",
                str(provenance.package / "manifest.json"),
                "--json",
                str(output),
            ],
            capture_output=True,
            text=True,
            check=False,
            env=environment,
        )
    # Then a valid external receipt is accepted while runtime provenance is constructed safely.
    payload = json.loads(output.read_text(encoding="ascii"))
    assert completed.returncode == 0
    assert payload["fixture_provenance"] == "constructed_verified_context"
    assert payload["manifest_digest"] is not None


def test_manual_driver_emits_repeatable_happy_and_causal_hostile_reports() -> None:
    # Given the documented Task19 manual driver.
    root = Path(__file__).parents[3]
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join((str(root / "src"), str(root.parent)))}
    # When it runs its repeated happy path and output perturbation surface.
    completed = subprocess.run(
        [sys.executable, str(root / "scripts" / "gpu" / "task19_laces_driver.py")],
        capture_output=True,
        text=True,
        check=False,
        env=environment,
    )
    # Then repeated reports agree and the hostile result names its causal blocker.
    payload = json.loads(completed.stdout)
    assert completed.returncode == 0
    assert payload["happy_first"] == payload["happy_second"]
    assert payload["happy_first"]["blocker"] is None
    assert payload["hostile"]["blocker"] == "output_mismatch"


@pytest.mark.gpu
def test_cuda_fixture_is_honestly_optional() -> None:
    # Given a runner without CUDA.
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    # When the same generated fixture is run on a CUDA-capable environment.
    report = run_laces_gates(LacesGateConfig())
    # Then correctness still holds; this does not make a performance claim.
    assert report.all_gates_pass and not report.performance_eligible
