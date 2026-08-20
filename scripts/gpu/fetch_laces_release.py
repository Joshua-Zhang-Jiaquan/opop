#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///

# How to run:
#   uv run scripts/gpu/fetch_laces_release.py --manifest gpu-env/laces-4096-source.json \
#     --download-only --offline-verify <external-cache>

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.parse
import urllib.request
from pathlib import Path, PurePosixPath
from typing import Final

from laces_release_manifest import (
    ArtifactRecord,
    CachePathEscape,
    ManifestSchemaError,
    Manifest,
    MismatchValue,
    failure_report,
    Report,
    ReleaseField,
    Repository,
    nested_json,
    validate_manifest,
    yaml_scalars,
)

CHUNK_BYTES: Final = 1024 * 1024
MARKER_NAME: Final = ".source-revision.json"


def _sha256(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        while chunk := stream.read(CHUNK_BYTES):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def _safe_cache_path(cache: Path, prefix: str, artifact_path: str) -> Path:
    if any(separator in prefix for separator in ("\\", ":")) or any(
        separator in artifact_path for separator in ("\\", ":")
    ):
        raise CachePathEscape(f"unsafe cache path: {prefix}/{artifact_path}")
    relative = PurePosixPath(prefix, artifact_path)
    if relative.is_absolute() or ".." in relative.parts:
        raise CachePathEscape(f"unsafe cache path: {relative}")
    root = cache.resolve(strict=False)
    candidate = root.joinpath(*relative.parts).resolve(strict=False)
    if not candidate.is_relative_to(root):
        raise CachePathEscape(f"unsafe cache path: {relative}")
    return candidate


def _download(repository: str, revision: str, artifact_path: str, destination: Path) -> None:
    encoded_path = urllib.parse.quote(artifact_path, safe="/")
    url = f"https://huggingface.co/{repository}/resolve/{revision}/{encoded_path}"
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".partial")
    request = urllib.request.Request(url, headers={"User-Agent": "opop-laces-audit/1"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response, partial.open("wb") as output:
            while chunk := response.read(CHUNK_BYTES):
                output.write(chunk)
        os.replace(partial, destination)
    finally:
        partial.unlink(missing_ok=True)


def _write_revision_marker(cache: Path, repository: Repository) -> None:
    prefix = repository["cache_prefix"]
    marker = _safe_cache_path(cache, prefix, MARKER_NAME)
    marker.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "repository": repository["id"],
        "revision": repository["revision"],
    }
    marker.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")


def _fetch_missing(cache: Path, repositories: list[Repository]) -> list[str]:
    downloaded: list[str] = []
    for repository in repositories:
        repository_id = repository["id"]
        revision = repository["revision"]
        prefix = repository["cache_prefix"]
        repository_downloaded = False
        for artifact in repository["artifacts"]:
            path = artifact["path"]
            destination = _safe_cache_path(cache, prefix, path)
            if destination.is_file():
                continue
            _download(repository_id, revision, path, destination)
            downloaded.append(f"{repository_id}:{path}")
            repository_downloaded = True
        if repository_downloaded:
            _write_revision_marker(cache, repository)
    return downloaded


def _revision_mismatches(
    cache: Path, repositories: list[Repository]
) -> list[dict[str, MismatchValue]]:
    mismatches: list[dict[str, MismatchValue]] = []
    for repository in repositories:
        marker_path = _safe_cache_path(cache, repository["cache_prefix"], MARKER_NAME)
        if not marker_path.is_file():
            mismatches.append({"repository": repository["id"], "reason": "marker_missing"})
            continue
        try:
            marker = json.loads(marker_path.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            mismatches.append(
                {"repository": repository["id"], "reason": "marker_invalid_json"}
            )
            continue
        if not isinstance(marker, dict):
            mismatches.append(
                {"repository": repository["id"], "reason": "marker_invalid_shape"}
            )
            continue
        expected = [repository["id"], repository["revision"]]
        observed = [str(marker.get("repository")), str(marker.get("revision"))]
        if observed != expected:
            mismatches.append(
                {"repository": repository["id"], "expected": expected, "observed": observed}
            )
    return mismatches


def _verify_artifacts(
    cache: Path, repositories: list[Repository]
) -> tuple[list[ArtifactRecord], list[dict[str, MismatchValue]]]:
    inventory: list[ArtifactRecord] = []
    mismatches: list[dict[str, MismatchValue]] = []
    for repository in repositories:
        prefix = repository["cache_prefix"]
        for artifact in repository["artifacts"]:
            path = artifact["path"]
            local_path = _safe_cache_path(cache, prefix, path)
            if not local_path.is_file():
                mismatches.append({"artifact": f"{repository['id']}:{path}", "reason": "missing"})
                continue
            observed_sha256, observed_size = _sha256(local_path)
            record: ArtifactRecord = {
                "repository": repository["id"],
                "revision": repository["revision"],
                "path": path,
                "categories": artifact["categories"],
                "size_bytes": observed_size,
                "sha256": observed_sha256,
            }
            inventory.append(record)
            if observed_sha256 != artifact["sha256"] or observed_size != artifact["size_bytes"]:
                mismatches.append(
                    {
                        "artifact": f"{repository['id']}:{path}",
                        "expected_sha256": artifact["sha256"],
                        "observed_sha256": observed_sha256,
                        "expected_size_bytes": artifact["size_bytes"],
                        "observed_size_bytes": observed_size,
                    }
                )
    return inventory, mismatches


def _config_mismatches(
    cache: Path, repositories: list[Repository], fields: list[ReleaseField]
) -> list[dict[str, MismatchValue]]:
    locations = {
        f"{repository['id']}:{artifact['path']}": _safe_cache_path(
            cache, repository["cache_prefix"], artifact["path"]
        )
        for repository in repositories
        for artifact in repository["artifacts"]
    }
    mismatches: list[dict[str, MismatchValue]] = []
    for field in fields:
        path = str(field["path"])
        source = locations[str(field["artifact"])]
        if field["format"] == "json":
            observed = nested_json(source, path)
        else:
            observed = yaml_scalars(source).get(path, field.get("default"))
        if observed != field["expected"]:
            mismatches.append(
                {"artifact": field["artifact"], "path": path, "expected": field["expected"], "observed": observed}
            )
    return mismatches


def _report(manifest: Manifest, cache: Path) -> tuple[Report, int]:
    repositories = manifest["repositories"]
    try:
        revisions = _revision_mismatches(cache, repositories)
        inventory, digests = _verify_artifacts(cache, repositories)
    except CachePathEscape:
        return failure_report(
            "cache_path_escape",
            repositories=repositories,
            static_code_inventory=manifest["static_code_inventory"],
        ), 1
    report: Report = {
        "verified": False,
        "status": "pending",
        "deserialization_attempted": False,
        "downloaded": [],
        "repository_revisions": [
            {"id": repository["id"], "revision": repository["revision"]}
            for repository in repositories
        ],
        "file_inventory": inventory,
        "static_code_inventory": manifest["static_code_inventory"],
        "mismatches": [],
    }
    if revisions:
        report["status"] = "revision_mismatch"
        report["mismatches"] = revisions
        return report, 1
    if digests:
        report["status"] = "digest_mismatch"
        report["mismatches"] = digests
        return report, 1
    fields = manifest["release_contract"]["fields"]
    try:
        configs = _config_mismatches(cache, repositories, fields)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return failure_report(
            "config_invalid_json",
            repositories=repositories,
            inventory=inventory,
            static_code_inventory=manifest["static_code_inventory"],
        ), 1
    if configs:
        report["status"] = "config_mismatch"
        report["mismatches"] = configs
        return report, 1
    report["verified"] = True
    report["status"] = "verified"
    return report, 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Download and verify pinned LACES release bytes")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--download-only", action="store_true", required=True)
    parser.add_argument("--offline-verify", type=Path, required=True, metavar="CACHE")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    try:
        manifest = validate_manifest(json.loads(args.manifest.read_text(encoding="utf-8")))
    except (UnicodeDecodeError, json.JSONDecodeError):
        report, exit_code = failure_report("manifest_invalid_json"), 1
    except ManifestSchemaError:
        report, exit_code = failure_report("manifest_invalid_shape"), 1
    else:
        report, exit_code = _report(manifest, args.offline_verify.resolve())
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(rendered, encoding="utf-8")
    sys.stdout.write(rendered)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
