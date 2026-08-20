from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import TypeAlias

JsonValue: TypeAlias = str | int | float | bool | None | list["JsonValue"] | dict[str, "JsonValue"]

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "gpu" / "fetch_laces_release.py"
MANIFEST_MODULE = REPO / "scripts" / "gpu" / "laces_release_manifest.py"
SOURCE_MANIFEST = REPO / "gpu-env" / "laces-4096-source.json"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _manifest_template(config: bytes) -> dict[str, JsonValue]:
    return {
        "schema_version": 1,
        "repositories": [
            {
                "id": "fixture/release",
                "revision": "fixture-revision",
                "cache_prefix": "fixture/release/fixture-revision",
                "license": "Apache-2.0",
                "artifacts": [
                    {
                        "path": "config.yaml",
                        "sha256": _sha256(config),
                        "size_bytes": len(config),
                        "categories": ["release_config"],
                    }
                ],
            }
        ],
        "release_contract": {
            "fields": [
                {
                    "artifact": "fixture/release:config.yaml",
                    "format": "yaml_scalar",
                    "path": "model.trajectory_state_blend",
                    "expected": 0.5,
                }
            ]
        },
        "static_code_inventory": [],
        "migration_map": [],
    }


def _write_manifest(tmp_path: Path, manifest: dict[str, JsonValue]) -> Path:
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return manifest_path


def _write_fixture(tmp_path: Path, config: bytes) -> tuple[Path, Path]:
    cache = tmp_path / "cache"
    artifact = cache / "fixture" / "release" / "fixture-revision" / "config.yaml"
    artifact.parent.mkdir(parents=True)
    artifact.write_bytes(config)
    artifact.parent.joinpath(".source-revision.json").write_text(
        json.dumps({"repository": "fixture/release", "revision": "fixture-revision"}),
        encoding="utf-8",
    )
    return _write_manifest(tmp_path, _manifest_template(config)), cache


def _verify(
    manifest: Path,
    cache: Path,
    environment: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--manifest",
            str(manifest),
            "--download-only",
            "--offline-verify",
            str(cache),
        ],
        cwd=REPO,
        check=False,
        capture_output=True,
        text=True,
        env=environment,
    )


def _isolated_python_env(tmp_path: Path, customization: str) -> dict[str, str]:
    (tmp_path / "sitecustomize.py").write_text(customization, encoding="utf-8")
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(tmp_path)
    return environment
