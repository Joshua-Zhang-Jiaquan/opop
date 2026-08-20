from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.gpu._fetch_laces_release_support import (
    _isolated_python_env,
    _manifest_template,
    _write_fixture,
    _verify,
    _write_manifest,
)


def test_offline_verify_reports_malformed_manifest_json(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{", encoding="utf-8")

    result = _verify(manifest, tmp_path / "cache")

    assert result.returncode == 1
    assert json.loads(result.stdout)["status"] == "manifest_invalid_json"


def test_offline_verify_rejects_repository_entry_that_is_not_object(tmp_path: Path) -> None:
    manifest = _manifest_template(b"model:\n  trajectory_state_blend: 0.5\n")
    manifest["repositories"] = ["oops"]
    environment = _isolated_python_env(
        tmp_path,
        "import urllib.request\n"
        "def forbidden_urlopen(*args, **kwargs):\n"
        "    raise AssertionError('manifest validation attempted network access')\n"
        "urllib.request.urlopen = forbidden_urlopen\n",
    )
    result = _verify(_write_manifest(tmp_path, manifest), tmp_path / "cache", environment)

    assert result.returncode == 1
    assert json.loads(result.stdout)["status"] == "manifest_invalid_shape"


def test_offline_verify_rejects_artifact_entry_that_is_not_object(tmp_path: Path) -> None:
    manifest = _manifest_template(b"model:\n  trajectory_state_blend: 0.5\n")
    manifest["repositories"][0]["artifacts"] = ["oops"]
    result = _verify(_write_manifest(tmp_path, manifest), tmp_path / "cache")

    assert result.returncode == 1
    assert json.loads(result.stdout)["status"] == "manifest_invalid_shape"


def test_offline_verify_rejects_non_list_categories(tmp_path: Path) -> None:
    manifest = _manifest_template(b"model:\n  trajectory_state_blend: 0.5\n")
    manifest["repositories"][0]["artifacts"][0]["categories"] = "release_config"
    result = _verify(_write_manifest(tmp_path, manifest), tmp_path / "cache")

    assert result.returncode == 1
    assert json.loads(result.stdout)["status"] == "manifest_invalid_shape"


def test_offline_verify_rejects_release_contract_that_is_not_object(tmp_path: Path) -> None:
    manifest = _manifest_template(b"model:\n  trajectory_state_blend: 0.5\n")
    manifest["release_contract"] = []
    result = _verify(_write_manifest(tmp_path, manifest), tmp_path / "cache")

    assert result.returncode == 1
    assert json.loads(result.stdout)["status"] == "manifest_invalid_shape"


def test_offline_verify_rejects_release_contract_fields_that_are_not_list(tmp_path: Path) -> None:
    manifest = _manifest_template(b"model:\n  trajectory_state_blend: 0.5\n")
    manifest["release_contract"]["fields"] = {}
    result = _verify(_write_manifest(tmp_path, manifest), tmp_path / "cache")

    assert result.returncode == 1
    assert json.loads(result.stdout)["status"] == "manifest_invalid_shape"


def test_offline_verify_rejects_release_field_that_is_not_object(tmp_path: Path) -> None:
    manifest = _manifest_template(b"model:\n  trajectory_state_blend: 0.5\n")
    manifest["release_contract"]["fields"] = ["oops"]
    result = _verify(_write_manifest(tmp_path, manifest), tmp_path / "cache")

    assert result.returncode == 1
    assert json.loads(result.stdout)["status"] == "manifest_invalid_shape"


@pytest.mark.parametrize("artifact_path", ["..\\..\\evil", "C:\\evil"])
def test_offline_verify_rejects_unsafe_artifact_paths(
    tmp_path: Path,
    artifact_path: str,
) -> None:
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
                        "path": artifact_path,
                        "sha256": "0" * 64,
                        "size_bytes": 1,
                        "categories": ["release_config"],
                    }
                ],
            }
        ],
        "release_contract": {"fields": []},
        "static_code_inventory": [],
        "migration_map": [],
    }
    result = _verify(_write_manifest(tmp_path, manifest), tmp_path / "cache")

    assert result.returncode == 1
    assert json.loads(result.stdout)["status"] == "cache_path_escape"


def test_offline_verify_reports_malformed_revision_marker(tmp_path: Path) -> None:
    manifest, cache = _write_fixture(tmp_path, b"model:\n  trajectory_state_blend: 0.5\n")
    (cache / "fixture" / "release" / "fixture-revision" / ".source-revision.json").write_text(
        "{",
        encoding="utf-8",
    )

    result = _verify(manifest, cache)

    assert result.returncode == 1
    assert json.loads(result.stdout)["mismatches"] == [
        {"repository": "fixture/release", "reason": "marker_invalid_json"}
    ]
