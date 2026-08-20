from __future__ import annotations

import importlib.util
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from types import ModuleType

import pytest

REPO = Path(__file__).resolve().parents[2]
LOCK = REPO / "gpu-env" / "lock.json"
CHECKSUM = REPO / "gpu-env" / "lock.json.sha256"
SCRIPT = REPO / "scripts" / "gpu" / "bootstrap_wsl.sh"
CANONICAL_LOCK_SHA256 = "f8f353ef2189e287955720fc21dde03da26ae672f2894a0f09025d63567be548"

APPROVED_DIGESTS = {
    "bubblewrap": "69abc30005d2186baf7737feacd8da35633b93cf5af38838ecff17c5f8e924f6",
    "cutlass": "94b356f853ea409fb0aa857a962b18c0c756aee24947e430101bf4f2657c5247",
    "flash_attention": "14609b65ebddd28d5087434b01019c9be093c92d44fe95def97b9f28905081dc",
    "torch": "cc241ffb20428f6a44c299ca06b934445606cf1fa48f3b68ef3af0a04c86bc3b",
    "triton": "21cab714d4fc9579b728f4d597660c9598fbbd52c1154896c71d2d42f9b61626",
}


def _shell_path(path: Path) -> str:
    if os.name != "nt":
        return str(path)
    drive = path.drive.removesuffix(":").lower()
    return f"/mnt/{drive}{path.as_posix()[2:]}"


def _run(*args: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", _shell_path(SCRIPT), *args],
        cwd=REPO,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        timeout=10,
    )


def _write_fake_modules(root: Path, *, grad_is_none: bool = False) -> None:
    torch = root / "torch"
    flash_attn = root / "flash_attn"
    torch.mkdir(parents=True)
    flash_attn.mkdir()
    (root / "triton.py").write_text('__version__ = "3.7.1"\n', encoding="utf-8")
    torch.joinpath("__init__.py").write_text(
        f"""__version__ = "2.9.0+cu130"
float16 = "float16"
class _Version:
    cuda = "13.0"
version = _Version()
def compiled_with_cxx11_abi():
    return True
class _Tensor:
    grad = True
    def float(self): return self
    def sum(self): return self
    def backward(self):
        if {grad_is_none}:
            self.grad = None
        return None
def randn(*args, **kwargs):
    return _Tensor()
""",
        encoding="utf-8",
    )
    flash_attn.joinpath("__init__.py").write_text(
        '__version__ = "2.8.3.post1"\ndef flash_attn_func(q, k, v, dropout_p=0.0): return q\n',
        encoding="utf-8",
    )


def test_lock_schema_preserves_approved_compatibility_tuple() -> None:
    # Given the committed GPU environment lock.
    payload = json.loads(LOCK.read_text(encoding="utf-8"))

    # When its compatibility and artifact records are inspected.
    compatibility = payload["compatibility"]
    artifacts = payload["artifacts"]

    # Then every approved version, ABI, architecture, and supplied digest is exact.
    assert payload["schema_version"] == 1
    assert compatibility == {
        "cxx11_abi": True,
        "cuda": "13.0",
        "device_sm": 89,
        "platform": "wsl2-x86_64",
        "python": "3.12",
        "torch": "2.9.0+cu130",
    }
    assert payload["components"] == {
        "bubblewrap": "0.11.2",
        "compute_sanitizer": "13.0",
        "cuda_toolkit": "13.0",
        "cutlass_cute": "4.6.1",
        "flash_attention": "2.8.3.post1",
        "triton": "3.7.1",
    }
    assert set(APPROVED_DIGESTS) <= set(artifacts)
    for name, digest in APPROVED_DIGESTS.items():
        assert artifacts[name]["sha256"] == digest
        assert artifacts[name]["url"].startswith("https://")


def test_detached_checksum_matches_lock_bytes() -> None:
    # Given the lock bytes and detached checksum.
    expected, filename = CHECKSUM.read_text(encoding="ascii").strip().split()

    # When the lock digest is calculated independently.
    observed = hashlib.sha256(LOCK.read_bytes()).hexdigest()

    # Then the detached checksum authenticates the exact lock file.
    assert filename == "lock.json"
    assert observed == expected


@pytest.mark.skipif(os.name == "nt" and shutil.which("wsl") is None, reason="WSL absent")
def test_tampered_copied_lock_fails_closed_before_install(tmp_path: Path) -> None:
    # Given a copied lock whose supplied artifact digest was deliberately changed.
    payload = json.loads(LOCK.read_text(encoding="utf-8"))
    payload["artifacts"]["flash_attention"]["sha256"] = "0" * 64
    copied_lock = tmp_path / "lock.json"
    copied_lock.write_text(json.dumps(payload), encoding="utf-8")
    report = tmp_path / "report.json"

    # When verify-only is invoked through the real WSL shell surface.
    result = _run(
        "--verify-only",
        "--lock",
        _shell_path(copied_lock),
        "--json",
        _shell_path(report),
    )

    # Then verification fails before installation with a machine-readable mismatch.
    assert result.returncode != 0
    assert json.loads(report.read_text(encoding="utf-8"))["status"] == "digest_mismatch"


@pytest.mark.skipif(os.name == "nt" and shutil.which("wsl") is None, reason="WSL absent")
def test_altered_lock_policy_and_fake_modules_cannot_pass_canonical_policy(
    tmp_path: Path,
) -> None:
    # Given approved artifact pins wrapped in altered policy metadata and importable fakes.
    payload = json.loads(LOCK.read_text(encoding="utf-8"))
    payload["policy"]["automatic_install"] = True
    copied_lock = tmp_path / "lock.json"
    copied_lock.write_text(json.dumps(payload), encoding="utf-8")
    fake_modules = tmp_path / "fake-modules"
    _write_fake_modules(fake_modules)
    report = tmp_path / "report.json"
    env = {**os.environ, "PYTHONPATH": _shell_path(fake_modules)}

    # When the copied lock is verified with fake modules visible on PYTHONPATH.
    result = _run(
        "--verify-only",
        "--lock",
        _shell_path(copied_lock),
        "--json",
        _shell_path(report),
        env=env,
    )

    # Then the immutable reviewed lock identity rejects it before module execution.
    failure = json.loads(report.read_text(encoding="utf-8"))
    assert result.returncode == 2
    assert failure["status"] == "lock_identity_mismatch"
    assert failure["installation_attempted"] is False


@pytest.mark.skipif(os.name == "nt" and shutil.which("wsl") is None, reason="WSL absent")
def test_malformed_lock_replaces_stale_compatible_report(tmp_path: Path) -> None:
    # Given a stale success report and a lock that has pins but lacks the required schema.
    malformed_lock = tmp_path / "lock.json"
    canonical = json.loads(LOCK.read_text(encoding="utf-8"))
    malformed_lock.write_text(json.dumps({"artifacts": canonical["artifacts"]}), encoding="utf-8")
    report = tmp_path / "report.json"
    report.write_text('{"schema_version":1,"status":"compatible"}\n', encoding="utf-8")

    # When schema verification runs through the CLI boundary.
    result = _run(
        "--verify-only",
        "--lock",
        _shell_path(malformed_lock),
        "--json",
        _shell_path(report),
    )

    # Then the stale compatible evidence is atomically replaced by structured failure.
    failure = json.loads(report.read_text(encoding="utf-8"))
    assert result.returncode == 2
    assert failure["status"] == "lock_invalid"
    assert failure["installation_attempted"] is False


@pytest.mark.skipif(os.name == "nt" and shutil.which("wsl") is None, reason="WSL absent")
def test_missing_option_value_is_bounded_and_replaces_stale_report(tmp_path: Path) -> None:
    # Given a stale compatible report and a trailing option with no value.
    report = tmp_path / "report.json"
    report.write_text('{"schema_version":1,"status":"compatible"}\n', encoding="utf-8")

    # When argument parsing reaches the missing lock value.
    result = _run("--verify-only", "--json", _shell_path(report), "--lock")

    # Then parsing exits deterministically and stale success evidence cannot survive.
    failure = json.loads(report.read_text(encoding="utf-8"))
    assert result.returncode == 64
    assert json.loads(result.stderr[result.stderr.rfind("{") :])["status"] == "cli_invalid"
    assert failure["status"] == "cli_invalid"
    assert failure["installation_attempted"] is False


@pytest.mark.skipif(os.name == "nt" and shutil.which("wsl") is None, reason="WSL absent")
def test_report_binds_acceptance_to_canonical_lock_and_artifact_provenance(
    tmp_path: Path,
) -> None:
    # Given the canonical lock and fake modules that expose every expected version.
    fake_modules = tmp_path / "fake-modules"
    _write_fake_modules(fake_modules)
    report = tmp_path / "report.json"
    env = {**os.environ, "PYTHONPATH": _shell_path(fake_modules)}

    # When the canonical verifier evaluates the environment.
    result = _run(
        "--verify-only",
        "--json",
        _shell_path(report),
        env=env,
    )

    # Then acceptance is false and its evidence names both trusted lock and package artifacts.
    evidence = json.loads(report.read_text(encoding="utf-8"))
    assert result.returncode != 0
    assert evidence["lock"]["canonical_sha256"] == CANONICAL_LOCK_SHA256
    assert evidence["lock"]["identity_verified"] is True
    assert evidence["acceptance"]["canonical_lock_identity"] is True
    assert evidence["acceptance"]["artifact_provenance"] is False
    assert evidence["acceptance"]["strict_plan_acceptance"] is False
    assert set(evidence["observed"]["packages"]) == {"flash_attn", "torch", "triton"}
    assert all(
        package["artifact_sha256"]
        == APPROVED_DIGESTS["flash_attention" if name == "flash_attn" else name]
        and package["provenance_verified"] is False
        for name, package in evidence["observed"]["packages"].items()
    )


@pytest.mark.skipif(os.name == "nt" and shutil.which("wsl") is None, reason="WSL absent")
def test_report_marks_runtime_smoke_unavailable_when_backward_leaves_no_grad(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given a verifier loaded directly with smoke prerequisites pinned to the happy path.
    report = tmp_path / "report.json"
    verify_script = REPO / "scripts" / "gpu" / "verify_wsl.py"
    monkeypatch.syspath_prepend(str(verify_script.parent))
    spec = importlib.util.spec_from_file_location("verify_wsl_test", verify_script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module.platform, "python_version", lambda: "3.12")
    monkeypatch.setattr(module.platform, "release", lambda: "kernel")
    monkeypatch.setattr(module.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(module.Path, "exists", lambda self: self.as_posix() == "/dev/dxg")
    monkeypatch.setattr(module.Path, "is_file", lambda self: self.as_posix() == "/usr/lib/wsl/lib/nvidia-smi")

    class _Tensor:
        def __init__(self) -> None:
            self.grad: bool | None = True

        def float(self) -> _Tensor:
            return self

        def sum(self) -> _Tensor:
            return self

        def backward(self) -> None: self.grad = None

    class _TorchModule(ModuleType):
        float16 = "float16"

        class _Version:
            cuda = "13.0"

        version = _Version()

        def compiled_with_cxx11_abi(self) -> bool:
            return True

        def randn(self, *args: object, **kwargs: object) -> _Tensor: return _Tensor()

    class _FlashAttnModule(ModuleType):
        flash_attn_func = staticmethod(lambda q, k, v, dropout_p=0.0: q)

    fake_torch = _TorchModule("torch")
    fake_flash_attn = _FlashAttnModule("flash_attn")
    fake_triton = ModuleType("triton")

    monkeypatch.setattr(
        module,
        "run_command",
        lambda command: subprocess.CompletedProcess(command, 0, "uuid,name,8.9,driver\n", ""),
    )
    monkeypatch.setattr(module, "package_provenance", lambda policy, artifact, expected_version: {"provenance_verified": True})
    monkeypatch.setattr(module.importlib, "import_module", lambda name: {"torch": fake_torch, "triton": fake_triton, "flash_attn": fake_flash_attn}[name])
    monkeypatch.setattr(module.sys, "argv", [str(verify_script), str(LOCK), str(report), str(LOCK)])

    # When the canonical verifier evaluates runtime smoke.
    result = module.main()

    # Then strict acceptance stays false and the runtime smoke reason is recorded.
    evidence = json.loads(report.read_text(encoding="utf-8"))
    assert result != 0
    assert evidence["smoke"]["flash_attention_forward_backward"] is False
    assert "runtime_smoke" in evidence["backends"]["torch_triton_flash_attention"]["reasons"]
    assert evidence["acceptance"]["runtime_smoke"] is False
    assert evidence["acceptance"]["strict_plan_acceptance"] is False
