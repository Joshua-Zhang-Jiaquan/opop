from __future__ import annotations

import json
from pathlib import Path

from tests.gpu._fetch_laces_release_support import (
    MANIFEST_MODULE,
    SOURCE_MANIFEST,
    _isolated_python_env,
    _sha256,
    _verify,
    _write_fixture,
)


def test_offline_verify_rejects_byte_corruption_as_digest_mismatch(tmp_path: Path) -> None:
    manifest, cache = _write_fixture(tmp_path, b"model:\n  trajectory_state_blend: 0.5\n")
    config = cache / "fixture" / "release" / "fixture-revision" / "config.yaml"
    config.write_bytes(config.read_bytes()[:-1] + b"1")

    result = _verify(manifest, cache)

    assert result.returncode == 1
    report = json.loads(result.stdout)
    assert report["status"] == "digest_mismatch"
    assert report["deserialization_attempted"] is False


def test_offline_verify_rejects_conflicting_release_field_as_config_mismatch(
    tmp_path: Path,
) -> None:
    manifest, cache = _write_fixture(tmp_path, b"model:\n  trajectory_state_blend: 0.7\n")

    result = _verify(manifest, cache)

    assert result.returncode == 1
    report = json.loads(result.stdout)
    assert report["status"] == "config_mismatch"
    assert report["mismatches"][0]["path"] == "model.trajectory_state_blend"
    assert report["deserialization_attempted"] is False


def test_offline_verify_reports_missing_artifact_without_network(tmp_path: Path) -> None:
    manifest, cache = _write_fixture(tmp_path, b"model:\n  trajectory_state_blend: 0.5\n")
    (cache / "fixture" / "release" / "fixture-revision" / "config.yaml").unlink()
    sentinel = tmp_path / "network-called"
    environment = _isolated_python_env(
        tmp_path,
        "import os\n"
        "import urllib.request\n"
        "from pathlib import Path\n"
        "def forbidden_urlopen(*args, **kwargs):\n"
        "    Path(os.environ['LACES_NETWORK_SENTINEL']).write_text('called')\n"
        "    raise AssertionError('offline verification attempted network access')\n"
        "urllib.request.urlopen = forbidden_urlopen\n",
    )
    environment["LACES_NETWORK_SENTINEL"] = str(sentinel)

    result = _verify(manifest, cache, environment=environment)

    assert not sentinel.exists()
    assert result.returncode == 1
    report = json.loads(result.stdout)
    assert report["status"] == "digest_mismatch"
    assert report["mismatches"][0]["reason"] == "missing"
    assert report["downloaded"] == []


def test_offline_verify_reports_malformed_json_config_field(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    artifact = cache / "fixture" / "release" / "fixture-revision" / "config.json"
    artifact.parent.mkdir(parents=True)
    artifact.write_text("{", encoding="utf-8")
    artifact.parent.joinpath(".source-revision.json").write_text(
        json.dumps({"repository": "fixture/release", "revision": "fixture-revision"}),
        encoding="utf-8",
    )
    manifest = {
        "schema_version": 1,
        "repositories": [
            {
                "id": "fixture/release",
                "revision": "fixture-revision",
                "cache_prefix": "fixture/release/fixture-revision",
                "license": "Apache-2.0",
                "artifacts": [
                    {
                        "path": "config.json",
                        "sha256": _sha256(b"{"),
                        "size_bytes": 1,
                        "categories": ["release_config"],
                    }
                ],
            }
        ],
        "release_contract": {
            "fields": [
                {
                    "artifact": "fixture/release:config.json",
                    "format": "json",
                    "path": "model.trajectory_state_blend",
                    "expected": 0.5,
                }
            ]
        },
        "static_code_inventory": [],
        "migration_map": [],
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    result = _verify(manifest_path, cache)

    assert result.returncode == 1
    assert json.loads(result.stdout)["status"] == "config_invalid_json"


def test_verifier_source_contains_no_unsafe_checkpoint_loading() -> None:
    source = MANIFEST_MODULE.read_text(encoding="utf-8")

    assert all(token not in source for token in ("torch.load", "pickle", "trust_remote_code", "importlib"))


def test_source_manifest_pins_complete_release_audit_inventory() -> None:
    manifest = json.loads(SOURCE_MANIFEST.read_text(encoding="utf-8"))
    repositories = {repository["id"]: repository for repository in manifest["repositories"]}
    release = repositories["SII-Jiaquan/StateDiffRWKV-2.9B-trajectory4096-pretrained"]
    backbone = repositories["RWKV/RWKV7-Goose-World3-2.9B-HF"]
    release_artifacts = {artifact["path"]: artifact for artifact in release["artifacts"]}
    categories = {
        category
        for repository in repositories.values()
        for artifact in repository["artifacts"]
        for category in artifact["categories"]
    }

    assert release["revision"] == "2c1d07678f833f5525c8f8d225a5199bdc028bbf"
    assert backbone["revision"] == "b742a96904c69424901f2b8cf729b67863168063"
    assert release_artifacts["model.pt"]["sha256"] == (
        "e6e939e1f3e00adec95720f87b508e722201be14f011d8459c437988bc381c09"
    )
    assert len(release["artifacts"]) == 5
    assert len(backbone["artifacts"]) == 15
    assert {"weights", "tokenizer", "vocab", "generation_config", "modeling_code"} <= categories
    assert len(manifest["static_code_inventory"]) == 3
    assert len(manifest["migration_map"]) == 4
