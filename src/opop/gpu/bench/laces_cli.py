from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path
import sys

from opop.gpu.integrations.laces_checkpoint import CheckpointSealError, load_sealed_checkpoint
from opop.gpu.integrations.laces_gate_provenance import FixtureProvenanceError
from opop.gpu.integrations.laces_manifest import ManifestSchemaError
from opop.gpu.integrations.laces_host_gates import LacesHostGateError
from opop.gpu.integrations.laces_runtime import BackendUnavailableError, LacesGateConfig, LacesGateError, run_laces_gates


def _trusted_manifest_digest(path: Path) -> str:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("--manifest must contain a sealed synthetic checkpoint manifest") from error
    if not isinstance(document, dict):
        raise ValueError("--manifest must contain a sealed synthetic checkpoint manifest")
    required = {"format", "version", "release_kind", "source_manifest", "synthetic_fixture", "weights", "schema"}
    if not required.issubset(document) or document.get("release_kind") != "synthetic_fixture":
        raise ValueError("--manifest must contain a sealed synthetic checkpoint manifest")
    digest = sha256(path.read_bytes()).hexdigest()
    try:
        load_sealed_checkpoint(path.parent, expected_manifest_sha256=digest)
    except (CheckpointSealError, ManifestSchemaError) as error:
        raise ValueError("--manifest must contain a sealed synthetic checkpoint manifest") from error
    return digest


def _failure_payload(error: Exception, requested: tuple[str, ...]) -> str:
    """Encode expected Task19 boundary failures without diagnostic timing data."""
    return json.dumps(
        {
            "error": {"detail": str(error), "type": type(error).__name__},
            "reports": {},
            "requested_backends": requested,
        },
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="opop.gpu.bench laces")
    parser.add_argument("--fixture", action="store_true")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--backends", default="generated")
    parser.add_argument("--json", type=Path)
    arguments = parser.parse_args(argv)
    requested = tuple(item for item in arguments.backends.split(",") if item)
    if not requested or any(item not in {"reference", "fla", "generated"} for item in requested):
        parser.error("--backends must contain reference, fla, or generated")
    try:
        manifest_digest = None
        if arguments.manifest is not None:
            if not arguments.manifest.is_file():
                raise LacesGateError("--manifest must name an existing sealed manifest")
            manifest_digest = _trusted_manifest_digest(arguments.manifest)
        reports = {}
        for backend in requested:
            report = run_laces_gates(
                LacesGateConfig(
                    fixture_only=arguments.fixture,
                    requested_backend=backend,
                    manifest_digest=manifest_digest,
                )
            )
            reports[backend] = json.loads(report.canonical_json())
        payload = json.dumps(
            {
                "fixture_provenance": "constructed_verified_context" if arguments.fixture else None,
                "manifest_digest": manifest_digest,
                "reports": reports,
                "requested_backends": requested,
            },
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        )
    except (
        BackendUnavailableError,
        CheckpointSealError,
        FixtureProvenanceError,
        LacesGateError,
        LacesHostGateError,
        ManifestSchemaError,
        ValueError,
    ) as error:
        payload = _failure_payload(error, requested)
        if arguments.json is not None:
            arguments.json.write_text(payload, encoding="ascii")
        print(payload, file=sys.stderr)
        return 1
    if arguments.json is not None:
        arguments.json.write_text(payload, encoding="ascii")
    print(payload)
    return 0 if all(item["blocker"] is None and all(item["gates"].values()) for item in reports.values()) else 1
