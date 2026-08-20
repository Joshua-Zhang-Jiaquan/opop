from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from opop.gpu.integrations.laces_checkpoint import (
    CheckpointSealError,
    _canonical,
    load_sealed_checkpoint as _load_sealed_checkpoint,
)
from opop.gpu.integrations.laces_conversion import seal_tensors


class _UnsafeGlobal:
    pass


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


_SCHEMA = [{"dtype": "float32", "name": "trajectory_denoiser.weight", "shape": [1], "sha256": "a5e3d7e1640d79a57c2892b088f2687db2afa0b88f4ed2f5203c8fbc5048f16f"}]
_TRUSTED_SEALS: dict[Path, str] = {}


def load_sealed_checkpoint(directory: Path):
    return _load_sealed_checkpoint(directory, expected_manifest_sha256=_TRUSTED_SEALS.get(directory, "0" * 64))


def _sealed_fixture(tmp_path: Path) -> Path:
    source = tmp_path / "source.pt"
    torch.save({"trajectory_dit.weight": torch.tensor([1.0])}, source)
    sealed = tmp_path / "sealed"
    receipt = seal_tensors(
        source,
        sealed,
        {"hidden_size": 1, "vocab_size": 2},
        {"a": 0, "b": 1},
        source_sha256=_sha256(source),
        expected_schema=_SCHEMA,
    )
    _TRUSTED_SEALS[sealed] = receipt.manifest_sha256
    return sealed


def test_load_sealed_checkpoint_round_trips_weights_config_and_tokenizer_offline(tmp_path: Path) -> None:
    # Given a tiny weights-only converted fixture with audited local code hashes.
    sealed = _sealed_fixture(tmp_path)

    # When the runtime loads it without a remote-code or pickle path.
    loaded = load_sealed_checkpoint(sealed)

    # Then exact tensors and canonical metadata are available from local artifacts only.
    assert loaded.tensors["trajectory_denoiser.weight"].tolist() == [1.0]
    assert loaded.config == {"hidden_size": 1, "vocab_size": 2}
    assert loaded.tokenizer_bytes == b'{"a":0,"b":1}'


@pytest.mark.parametrize("mutator", ["unknown_prefix", "missing_tensor", "extra_tensor", "code_hash"])
def test_load_sealed_checkpoint_rejects_integrity_and_key_failures(
    tmp_path: Path, mutator: str
) -> None:
    # Given a valid sealed fixture changed after conversion.
    sealed = _sealed_fixture(tmp_path)
    manifest = sealed / "manifest.json"
    document = json.loads(manifest.read_text(encoding="utf-8"))
    match mutator:
        case "unknown_prefix":
            document["tensor_keys"] = ["unapproved.weight"]
        case "missing_tensor":
            document["tensor_keys"] = []
        case "extra_tensor":
            document["tensor_keys"] = ["trajectory_denoiser.weight", "extra.weight"]
        case "code_hash":
            document["code_hashes"]["rwkv7.py"] = "0" * 64
        case unreachable:
            raise AssertionError(unreachable)
    manifest.write_text(json.dumps(document), encoding="utf-8")

    # When the offline loader validates the sealed package.
    # Then every mismatch fails closed before a model can be constructed.
    with pytest.raises(CheckpointSealError):
        load_sealed_checkpoint(sealed)


def test_seal_tensors_uses_weights_only_cpu_and_exactly_two_prefix_migrations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given a checkpoint whose approved migration needs to be performed.
    source = tmp_path / "source.pt"
    torch.save({"latent_dit.weight": torch.tensor([2.0])}, source)
    observed: dict[str, object] = {}
    original_load = torch.load

    def checked_load(*args: object, **kwargs: object) -> object:
        observed.update(kwargs)
        return original_load(*args, **kwargs)

    monkeypatch.setattr(torch, "load", checked_load)

    # When it is converted through the only supported loader.
    sealed = tmp_path / "sealed"
    receipt = seal_tensors(source, sealed, {"hidden_size": 1}, {"a": 0}, source_sha256=_sha256(source), expected_schema=[{"dtype": "float32", "name": "latent_denoiser.weight", "shape": [1], "sha256": "f25d7f9fed4371b1546cc22d7f9b0f84138664fde3538f8724e2cde45d38e513"}])
    _TRUSTED_SEALS[sealed] = receipt.manifest_sha256

    # Then CPU map location and weights-only loading are mandatory.
    assert observed == {"map_location": "cpu", "weights_only": True}
    assert load_sealed_checkpoint(sealed).tensors["latent_denoiser.weight"].tolist() == [2.0]


def test_loader_rejects_path_escape_and_never_uses_torch_load(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Given a sealed fixture whose manifest tries to escape its directory.
    sealed = _sealed_fixture(tmp_path)
    manifest = sealed / "manifest.json"
    document = json.loads(manifest.read_text(encoding="utf-8"))
    document["weights"] = "../source.pt"
    manifest.write_text(json.dumps(document), encoding="utf-8")
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: pytest.fail("runtime torch.load"))

    # When runtime loading is attempted.
    # Then path validation rejects it before any pickle-capable API is touched.
    with pytest.raises(CheckpointSealError):
        load_sealed_checkpoint(sealed)


def test_loader_rejects_recanonicalized_tensor_hash_tampering(tmp_path: Path) -> None:
    # Given a valid package whose per-tensor provenance is changed and recanonicalized.
    sealed = _sealed_fixture(tmp_path)
    manifest = sealed / "manifest.json"
    document = json.loads(manifest.read_text(encoding="utf-8"))
    document["tensor_hashes"]["trajectory_denoiser.weight"] = "0" * 64
    manifest.write_bytes(_canonical(document))

    # When the runtime checks the semantic manifest content.
    # Then canonical JSON alone cannot hide a tensor digest substitution.
    with pytest.raises(CheckpointSealError, match="trusted seal manifest digest"):
        load_sealed_checkpoint(sealed)


def test_loader_refuses_a_synthetic_package_relabelled_as_pinned(tmp_path: Path) -> None:
    # Given a canonical package falsely declared as a pinned vendor release.
    sealed = _sealed_fixture(tmp_path)
    manifest = sealed / "manifest.json"
    document = json.loads(manifest.read_text(encoding="utf-8"))
    document["release_kind"] = "pinned_release"
    manifest.write_bytes(_canonical(document))

    # When the runtime has no manifest-bound audited vendor bundle.
    # Then it cannot acquire a pinned identity without the complete pinned bundle.
    with pytest.raises(CheckpointSealError, match="trusted seal manifest digest"):
        load_sealed_checkpoint(sealed)


def test_safetensors_fixture_is_not_accepted_without_manifest(tmp_path: Path) -> None:
    # Given a loose safetensors file.
    loose = tmp_path / "loose"
    loose.mkdir()
    save_file({"weight": torch.tensor([1])}, loose / "weights.safetensors")

    # When it is offered to the runtime.
    # Then an unsealed artifact is rejected.
    with pytest.raises(CheckpointSealError):
        load_sealed_checkpoint(loose)


def test_sealer_refuses_unsafe_pickle_global_without_a_bypass(tmp_path: Path) -> None:
    # Given a checkpoint containing an object not permitted by weights-only loading.
    source = tmp_path / "unsafe.pt"
    torch.save({"unsafe": _UnsafeGlobal()}, source)

    # When the conversion worker reads it with its only permitted deserializer.
    # Then unsafe input is rejected rather than retrying with pickle enabled.
    with pytest.raises(CheckpointSealError, match="unsafe global"):
        seal_tensors(source, tmp_path / "sealed", {}, {}, source_sha256=_sha256(source), expected_schema=[])


def test_sealer_rejects_every_source_key_outside_the_two_audited_prefixes(tmp_path: Path) -> None:
    # Given a source checkpoint carrying one apparently harmless but unapproved key.
    source = tmp_path / "unapproved.pt"
    torch.save({"trajectory_dit.weight": torch.tensor([1]), "backbone.weight": torch.tensor([2])}, source)

    # When the conversion boundary reads the source state mapping.
    # Then it rejects before publishing any sealed artifact instead of self-declaring the key schema.
    with pytest.raises(CheckpointSealError, match="approved migration prefixes"):
        seal_tensors(source, tmp_path / "sealed", {}, {}, source_sha256=_sha256(source), expected_schema=[])
    assert not (tmp_path / "sealed").exists()


def test_seal_cli_rejects_forged_worker_environment_before_source_conversion(tmp_path: Path) -> None:
    # Given a host process that forges the former environment-only worker marker.
    source = tmp_path / "source.pt"
    config = tmp_path / "config.json"
    tokenizer = tmp_path / "tokenizer.json"
    torch.save({"trajectory_dit.weight": torch.tensor([1])}, source)
    config.write_text("{}", encoding="utf-8")
    tokenizer.write_text("{}", encoding="utf-8")
    script = Path(__file__).parents[3] / "scripts" / "gpu" / "seal_laces_checkpoint.py"

    # When direct worker execution inherits the forged marker.
    result = subprocess.run(
        [sys.executable, str(script), "--worker", "--source", str(source), "--source-sha256", _sha256(source), "--config", str(config), "--tokenizer", str(tokenizer), "--output", str(tmp_path / "output")],
        capture_output=True,
        check=False,
        env={**os.environ, "OPOP_CPU_SEAL_WORKER": "1", "PYTHONPATH": str(Path(__file__).parents[3] / "src")},
        text=True,
    )

    # Then authorization requires an OS-backed sandbox proof and no output is created.
    assert result.returncode == 1
    assert "awaiting_approved_cpu_runtime_closure" in result.stdout
    assert not (tmp_path / "output").exists()


def test_seal_cli_fails_closed_when_cpu_bubblewrap_is_unavailable(tmp_path: Path) -> None:
    # Given minimum local files but no approved CPU Bubblewrap executable.
    source = tmp_path / "source.pt"
    config = tmp_path / "config.json"
    tokenizer = tmp_path / "tokenizer.json"
    torch.save({"weight": torch.tensor([1])}, source)
    config.write_text("{}", encoding="utf-8")
    tokenizer.write_text("{}", encoding="utf-8")
    script = Path(__file__).parents[3] / "scripts" / "gpu" / "seal_laces_checkpoint.py"

    # When an ordinary host process requests conversion.
    result = subprocess.run(
        [sys.executable, str(script), "--source", str(source), "--source-sha256", _sha256(source), "--config", str(config), "--tokenizer", str(tokenizer), "--output", str(tmp_path / "output"), "--bwrap", str(tmp_path / "missing-bwrap")],
        capture_output=True, text=True, check=False,
    )

    # Then the missing isolation prerequisite fails closed rather than converting directly.
    assert result.returncode == 1
    assert "cpu_sandbox_unavailable" in result.stdout


def test_seal_cli_rejects_direct_worker_execution(tmp_path: Path) -> None:
    # Given a request that attempts to address the conversion worker directly.
    script = Path(__file__).parents[3] / "scripts" / "gpu" / "seal_laces_checkpoint.py"

    # When the worker flag is invoked without Bubblewrap's sealed environment.
    result = subprocess.run([sys.executable, str(script), "--worker", "--source", str(tmp_path / "none.pt"), "--source-sha256", "0" * 64, "--config", str(tmp_path / "none.json"), "--tokenizer", str(tmp_path / "none-tokenizer.json"), "--output", str(tmp_path / "output")], capture_output=True, text=True, check=False)

    # Then direct host conversion is rejected before source access or deserialization.
    assert result.returncode == 1
    assert "awaiting_approved_cpu_runtime_closure" in result.stdout
