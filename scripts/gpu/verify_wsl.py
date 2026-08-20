from __future__ import annotations

import hashlib
import importlib
import json
import os
import platform
import stat
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from wsl_lock_policy import (
    CANONICAL_LOCK_SHA256,
    PACKAGE_POLICIES,
    JsonValue,
    LockSchemaError,
    package_provenance,
    require_mapping,
    validate_lock,
)


def write_report(path: Path, payload: dict[str, JsonValue]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def fail(path: Path, status: str, detail: str, exit_code: int) -> None:
    payload: dict[str, JsonValue] = {
        "schema_version": 1,
        "status": status,
        "detail": detail,
        "installation_attempted": False,
    }
    write_report(path, payload)
    print(json.dumps({"status": status, "detail": detail}, sort_keys=True), file=sys.stderr)
    raise SystemExit(exit_code)


def run_command(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, check=False, capture_output=True, text=True, timeout=10)


def main() -> int:
    lock_path = Path(sys.argv[1])
    report_path = Path(sys.argv[2])
    canonical_lock = Path(sys.argv[3])
    try:
        canonical_bytes = canonical_lock.read_bytes()
        canonical_digest = hashlib.sha256(canonical_bytes).hexdigest()
        checksum_fields = canonical_lock.with_name("lock.json.sha256").read_text(encoding="ascii").split()
        if canonical_digest != CANONICAL_LOCK_SHA256 or checksum_fields != [CANONICAL_LOCK_SHA256, "lock.json"]:
            fail(report_path, "canonical_integrity_error", "canonical lock does not match embedded reviewed identity", 2)
        canonical = validate_lock(json.loads(canonical_bytes))
        lock_bytes = lock_path.read_bytes()
        lock = validate_lock(json.loads(lock_bytes))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError, LockSchemaError) as exc:
        fail(report_path, "lock_invalid", f"{type(exc).__name__}: {exc}", 2)
    lock_digest = hashlib.sha256(lock_bytes).hexdigest()
    if lock_digest != CANONICAL_LOCK_SHA256 or lock_bytes != canonical_bytes:
        candidate_artifacts = require_mapping(lock["artifacts"], "artifacts")
        canonical_artifacts = require_mapping(canonical["artifacts"], "artifacts")
        status = "digest_mismatch" if candidate_artifacts != canonical_artifacts else "lock_identity_mismatch"
        fail(report_path, status, "candidate lock is not byte-identical to the reviewed canonical lock", 2)

    expected = require_mapping(lock["compatibility"], "compatibility")
    components = require_mapping(lock["components"], "components")
    artifacts = require_mapping(lock["artifacts"], "artifacts")
    observed: dict[str, JsonValue] = {
        "python": platform.python_version(),
        "kernel": platform.release(),
        "machine": platform.machine(),
        "dev_dxg": Path("/dev/dxg").exists(),
    }
    nvidia_smi = Path("/usr/lib/wsl/lib/nvidia-smi")
    if nvidia_smi.is_file():
        query = run_command([str(nvidia_smi), "--query-gpu=uuid,name,compute_cap,driver_version", "--format=csv,noheader"])
        fields = [field.strip() for field in query.stdout.strip().split(",")]
        if query.returncode == 0 and len(fields) == 4 and fields[2].replace(".", "").isdigit():
            observed.update({"device_uuid": fields[0], "device_name": fields[1], "sm": int(fields[2].replace(".", "")), "driver": fields[3]})

    package_records: dict[str, JsonValue] = {}
    mandatory_reasons: list[JsonValue] = []
    modules: dict[str, ModuleType] = {}
    for policy in PACKAGE_POLICIES:
        artifact = require_mapping(artifacts[policy.artifact], f"artifacts.{policy.artifact}")
        expected_version_value = expected[policy.version_source] if policy.version_source == "torch" else components[policy.version_source]
        expected_version = str(expected_version_value)
        record = package_provenance(policy, artifact, expected_version)
        package_records[policy.module] = record
        if record["provenance_verified"] is not True:
            mandatory_reasons.append(f"{policy.module}_provenance")
            continue
        try:
            modules[policy.module] = importlib.import_module(policy.module)
        except (ImportError, OSError) as exc:
            record["import_error"] = f"{type(exc).__name__}: {exc}"
            mandatory_reasons.append(f"{policy.module}_import")
    observed["packages"] = package_records
    if sys.version_info[:2] != (3, 12):
        mandatory_reasons.append("python_version")
    if observed["dev_dxg"] is not True:
        mandatory_reasons.append("dev_dxg")
    if observed.get("sm") != expected["device_sm"]:
        mandatory_reasons.append("device_sm")

    smoke: dict[str, JsonValue] = {"attempted": False}
    if not mandatory_reasons:
        torch = modules["torch"]
        observed["torch_cuda_runtime"] = getattr(torch.version, "cuda", None)
        observed["torch_cxx11_abi"] = bool(torch.compiled_with_cxx11_abi())
        if observed["torch_cuda_runtime"] != expected["cuda"]:
            mandatory_reasons.append("cuda_runtime")
        if observed["torch_cxx11_abi"] is not expected["cxx11_abi"]:
            mandatory_reasons.append("cxx11_abi")
        if not mandatory_reasons:
            try:
                flash_attn_func = modules["flash_attn"].flash_attn_func
                tensor = torch.randn((1, 8, 2, 64), device="cuda", dtype=torch.float16, requires_grad=True)
                output = flash_attn_func(tensor, tensor, tensor, dropout_p=0.0)
                output.float().sum().backward()
                smoke = {"attempted": True, "cuda_tensor": True, "flash_attention_forward_backward": tensor.grad is not None}
                if smoke["flash_attention_forward_backward"] is not True:
                    mandatory_reasons.append("runtime_smoke")
            except (AttributeError, OSError, RuntimeError) as exc:
                smoke = {"attempted": True, "error": f"{type(exc).__name__}: {exc}"}
                mandatory_reasons.append("runtime_smoke")

    mandatory_state = "execute" if not mandatory_reasons else "unavailable"
    nvcc = Path("/usr/local/cuda-13.0/bin/nvcc")
    sanitizer = Path("/usr/local/cuda-13.0/bin/compute-sanitizer")
    compiler_available = nvcc.is_file() and sanitizer.is_file()
    observed["nvcc"] = str(nvcc) if nvcc.is_file() else None
    observed["compute_sanitizer"] = str(sanitizer) if sanitizer.is_file() else None
    compiler_state = "execute" if compiler_available else "emit_only"
    bwrap = Path("/usr/bin/bwrap")
    bwrap_detail: dict[str, JsonValue] = {"path": str(bwrap) if bwrap.is_file() else None}
    if bwrap.is_file():
        version = run_command([str(bwrap), "--version"]).stdout.strip()
        bwrap_detail.update({"version": version, "setuid": bool(os.stat(bwrap).st_mode & stat.S_ISUID)})
    bwrap_detail["reason"] = "installed_binary_artifact_provenance_unverified" if bwrap.is_file() else "binary_missing"

    artifact_provenance = all(
        isinstance(record, dict) and record.get("provenance_verified") is True for record in package_records.values()
    )
    status = "compatible" if mandatory_state == "execute" else "compatibility_stop"
    backends: dict[str, JsonValue] = {
        "torch_triton_flash_attention": {"state": mandatory_state, "reasons": mandatory_reasons},
        "cutlass_cute_cuda": {
            "state": compiler_state,
            "reason": None if compiler_available else "nvcc_or_compute_sanitizer_missing",
        },
        "bubblewrap": {"state": "unavailable", **bwrap_detail},
    }
    report: dict[str, JsonValue] = {
        "schema_version": 1,
        "status": status,
        "lock": {
            "path": str(lock_path),
            "sha256": lock_digest,
            "canonical_sha256": CANONICAL_LOCK_SHA256,
            "identity_verified": True,
        },
        "installation_attempted": False,
        "expected": {"compatibility": expected, "components": components, "artifacts": artifacts},
        "observed": observed,
        "backends": backends,
        "smoke": smoke,
        "acceptance": {
            "canonical_lock_identity": True,
            "artifact_provenance": artifact_provenance,
            "runtime_smoke": smoke.get("flash_attention_forward_backward") is True,
            "strict_plan_acceptance": status == "compatible" and artifact_provenance,
        },
    }
    write_report(report_path, report)
    print(json.dumps({"status": status, "backends": backends}, sort_keys=True))
    return 0 if status == "compatible" else 3


if __name__ == "__main__":
    raise SystemExit(main())
