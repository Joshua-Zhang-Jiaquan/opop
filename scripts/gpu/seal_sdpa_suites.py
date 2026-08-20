# /// script
# requires-python = ">=3.12"
# ///
from __future__ import annotations

import argparse
import json
import os
import stat
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BENCHMARK_MODULES = REPO / "benchmarks" / "gpu"
sys.path.insert(0, str(BENCHMARK_MODULES))

from sdpa_protocol import (  # noqa: E402
    SuiteIntegrityError,
    canonical_bytes,
    enumerate_cases,
    public_protocol_hash,
    verify_final_vault_bytes,
)

_FINAL_VAULT_MAX_BYTES = 16 * 1024 * 1024
_LOCK_MAX_BYTES = 4 * 1024


class VaultLocationError(RuntimeError):
    pass


def _report(status: str, **fields: bool | int | str) -> None:
    print(json.dumps({"status": status, **fields}, ensure_ascii=True, sort_keys=True))


def _external_path(path: Path, *, must_exist: bool) -> Path:
    external_path = path.resolve(strict=must_exist)
    repository = REPO.resolve(strict=True)
    if external_path == repository or repository in external_path.parents:
        raise VaultLocationError("final vault must be outside the repository")
    return external_path


def _read_regular_file(path: Path, limit: int) -> bytes:
    with path.open("rb") as source:
        descriptor_stat = os.fstat(source.fileno())
        if not stat.S_ISREG(descriptor_stat.st_mode):
            raise SuiteIntegrityError("final suite integrity check failed")
        raw = source.read(limit + 1)
    if len(raw) > limit:
        raise SuiteIntegrityError("final suite integrity check failed")
    return raw


def _locked_digest(lock_bytes: bytes) -> str:
    try:
        value = json.loads(lock_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise SuiteIntegrityError("final suite integrity check failed") from error
    required = {
        "acceptance",
        "final_vault_sha256",
        "public_protocol_sha256",
        "schema_version",
        "suite_id",
    }
    if not isinstance(value, dict) or canonical_bytes(value) != lock_bytes or set(value) != required:
        raise SuiteIntegrityError("final suite integrity check failed")
    digest = value.get("final_vault_sha256")
    valid_digest = (
        isinstance(digest, str)
        and len(digest) == 64
        and all(character in "0123456789abcdef" for character in digest)
    )
    if (
        value.get("acceptance") != "external_evaluator"
        or value.get("schema_version") != 2
        or value.get("suite_id") != "sdpa-final-v1"
        or value.get("public_protocol_sha256") != public_protocol_hash()
        or not valid_digest
    ):
        raise SuiteIntegrityError("final suite integrity check failed")
    assert isinstance(digest, str)
    return digest


def _seal(final_in: Path, lock_in: Path, final_out: Path) -> int:
    source = _external_path(final_in, must_exist=True)
    lock = _external_path(lock_in, must_exist=True)
    destination = _external_path(final_out, must_exist=False)
    expected = _read_regular_file(source, _FINAL_VAULT_MAX_BYTES)
    expected_digest = _locked_digest(_read_regular_file(lock, _LOCK_MAX_BYTES))
    verify_final_vault_bytes(expected, expected_digest)
    if destination.exists():
        if _read_regular_file(destination, _FINAL_VAULT_MAX_BYTES) != expected:
            raise SuiteIntegrityError("final suite integrity check failed")
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("xb") as output:
            output.write(expected)
        os.chmod(destination, 0o600)
    final_cases = len(enumerate_cases("final", "architecture"))
    tuning_cases = len(enumerate_cases("tuning", "architecture"))
    final_shapes = {(case.axes.batch, case.axes.seqlen) for case in enumerate_cases("final", "architecture")}
    tuning_shapes = {(case.axes.batch, case.axes.seqlen) for case in enumerate_cases("tuning", "architecture")}
    _report(
        "sealed",
        final_cases_per_architecture=final_cases,
        tuning_cases_per_architecture=tuning_cases,
        disjoint=final_shapes.isdisjoint(tuning_shapes),
        canonical=True,
        complete=True,
        permissions="owner_only_0600" if os.name != "nt" else "external_vault_windows_inherited_acl",
        final_vault_sha256=expected_digest,
        public_protocol_sha256=public_protocol_hash(),
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Seal the preregistered exact-SDPA final suite")
    parser.add_argument("--final-in", type=Path, required=True)
    parser.add_argument("--lock-in", type=Path, required=True)
    parser.add_argument("--final-out", type=Path, required=True)
    parser.add_argument("--check", action="store_true", required=True)
    args = parser.parse_args(argv)
    try:
        return _seal(args.final_in, args.lock_in, args.final_out)
    except VaultLocationError:
        _report("held_out_leakage")
        return 1
    except (SuiteIntegrityError, OSError):
        _report("suite_integrity_error")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
