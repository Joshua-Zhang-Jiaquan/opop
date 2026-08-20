from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
import torch

from opop.gpu.integrations.laces_checkpoint import CheckpointSealError, load_sealed_checkpoint
from opop.gpu.integrations.laces_conversion import seal_tensors

_SCHEMA = [{"dtype": "float32", "name": "trajectory_denoiser.weight", "shape": [1], "sha256": "a5e3d7e1640d79a57c2892b088f2687db2afa0b88f4ed2f5203c8fbc5048f16f"}]


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_synthetic_conversion_cannot_claim_a_pinned_release_identity(tmp_path: Path) -> None:
    # Given a synthetic source checkpoint offered an unaudited pinned identity.
    source = tmp_path / "source.pt"
    torch.save({"trajectory_dit.weight": torch.tensor([1.0])}, source)
    package = tmp_path / "package"

    # When the synthetic conversion boundary is asked to seal it as a pinned release.
    # Then it refuses before creating an artifact that could claim external authenticity.
    with pytest.raises(CheckpointSealError, match="synthetic conversion cannot claim"):
        seal_tensors(source, package, {"hidden_size": 1}, {"a": 0}, source_sha256=_digest(source), expected_schema=_SCHEMA, release_kind="pinned_release")
    assert not package.exists()


def test_synthetic_manifest_uses_v3_and_exposes_raw_fixture_assets_only(tmp_path: Path) -> None:
    # Given a synthetic fixture made from a weights-only checkpoint.
    source = tmp_path / "source.pt"
    torch.save({"trajectory_dit.weight": torch.tensor([1.0])}, source)
    package = tmp_path / "package"
    receipt = seal_tensors(source, package, {"hidden_size": 1}, {"a": 0}, source_sha256=_digest(source), expected_schema=_SCHEMA)

    # When it is loaded locally.
    fixture = load_sealed_checkpoint(package, expected_manifest_sha256=receipt.manifest_sha256)

    # Then v3 synthetic data is raw fixture data, not a runnable tokenizer.
    assert fixture.release_kind == "synthetic_fixture"
    assert fixture.tokenizer_bytes == b'{"a":0}'
