from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import tempfile
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Final

from .domain import CampaignReceipt, ExperimentConfig, receipt_bytes
from .novelty import FinalResults, load_final_results, novelty_summary_bytes
from .task21 import Task21EvidenceError, root_task21_evidence_path, selected_policy_receipt_bytes

_SCHEMA: Final[str] = "opop.task22.freeze.v1"


@dataclass(frozen=True, slots=True)
class FrozenCampaign:
    root: Path
    manifest_hash: str


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _relative(path: Path) -> str:
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("freeze path must be relative and contained")
    return path.as_posix()


def _write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def _copy_tree(source: Path, destination: Path) -> None:
    if source.is_symlink() or not source.is_dir():
        raise ValueError("campaign artifact root must be a real directory")
    for path in sorted(source.rglob("*")):
        relative = path.relative_to(source)
        target = destination / relative
        if path.is_symlink():
            raise ValueError("symlinks are forbidden in frozen evidence")
        if path.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        elif path.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            _write(target, path.read_bytes())
        else:
            raise ValueError("frozen evidence must contain regular files only")


def _receipt_path(receipt: CampaignReceipt) -> Path:
    return Path("receipts") / receipt.method.value / str(receipt.seed) / receipt.operation_family / f"{receipt.architecture}.json"


def _scope(receipt: CampaignReceipt) -> str:
    return f"{receipt.method.value}/{receipt.seed}/{receipt.operation_family}/{receipt.architecture}"


def _chronology(root: Path, receipts: tuple[CampaignReceipt, ...]) -> None:
    events: list[tuple[str, str | None]] = [("TuningStarted", None)]
    events.extend(("CampaignFailed" if receipt.failures else "CampaignCompleted", _scope(receipt)) for receipt in receipts)
    events.extend((("AllCampaignsClosed", None), ("PromotionClosed", None), ("FreezeFinalized", None)))
    prefix = "0" * 64
    timestamp = time.time_ns()
    rows: list[bytes] = []
    for sequence, (event, scope) in enumerate(events):
        body = {"event": event, "prefix_hash": prefix, "sequence": sequence, "timestamp_ns": timestamp + sequence}
        if scope is not None:
            body["scope"] = scope
        digest = hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        body["event_hash"] = digest
        rows.append(json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8") + b"\n")
        prefix = digest
    _write(root / "chronology.jsonl", b"".join(rows))


def _source_files() -> tuple[Path, ...]:
    package = Path(__file__).resolve().parents[1]
    return tuple(sorted(path for path in package.rglob("*.py") if path.is_file() and not path.is_symlink()))


def _copy_closure_source(root: Path, config: ExperimentConfig | None) -> None:
    project = Path(__file__).resolve().parents[4]
    for source in _source_files():
        relative = Path("closure") / "source" / source.relative_to(project)
        _write(root / relative, source.read_bytes())
    for source in (project / "uv.lock", project / "gpu-env" / "lock.json", project / "gpu-env" / "lock.json.sha256"):
        if source.is_file() and not source.is_symlink():
            _write(root / "closure" / source.relative_to(project), source.read_bytes())
    if config is not None and config.source_path is not None:
        _write(root / "closure" / "config.yaml", config.source_path.read_bytes())
    task21 = config.task21_evidence_path if config is not None else Path(__file__).with_name("task21_outer_receipt.json")
    authoritative_task21 = root_task21_evidence_path()
    try:
        authoritative_bytes = authoritative_task21.read_bytes()
        receipt = task21.read_bytes()
        if receipt != selected_policy_receipt_bytes(authoritative_bytes):
            raise Task21EvidenceError("Task21 selected-policy receipt is not derived from authoritative evidence")
    except OSError as error:
        raise Task21EvidenceError("authoritative Task21 evidence cannot be copied") from error
    _write(root / "closure" / "task21-authoritative-evidence.json", authoritative_bytes)
    _write(root / "closure" / "task21_outer_receipt.json", receipt)
    final_results: FinalResults | None = None
    if config is not None and config.final_results_path is not None:
        encoded = config.final_results_path.read_bytes()
        final_results = load_final_results(encoded)
        _write(root / "closure" / "final-results.json", encoded)
    _write(root / "closure" / "novelty-summary.json", novelty_summary_bytes(final_results))


def _manifest(root: Path) -> str:
    files = { _relative(path.relative_to(root)): _sha(path) for path in sorted(root.rglob("*")) if path.is_file() }
    if len(files) != len(set(files)):
        raise ValueError("duplicate frozen artifact path")
    payload = {"files": files, "schema": _SCHEMA}
    manifest = root / "freeze-manifest.json"
    _write(manifest, json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8") + b"\n")
    digest = _sha(manifest)
    _write(root / "freeze-manifest.sha256", (digest + "\n").encode("ascii"))
    return digest


def _readonly(root: Path) -> None:
    for path in root.rglob("*"):
        if path.is_file():
            path.chmod(stat.S_IREAD)
        elif path.is_dir():
            path.chmod(stat.S_IREAD | stat.S_IEXEC)
    root.chmod(stat.S_IREAD | stat.S_IEXEC)


def freeze_campaign(receipts: tuple[CampaignReceipt, ...], root: Path, config: ExperimentConfig | None = None) -> FrozenCampaign:
    if root.exists() or not receipts:
        raise FileExistsError(root) if root.exists() else ValueError("cannot freeze empty receipts")
    parent = root.parent
    parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{root.name}.", dir=parent))
    try:
        seen: set[str] = set()
        for receipt in receipts:
            scope = _scope(receipt)
            if scope in seen:
                raise ValueError("duplicate campaign scope")
            seen.add(scope)
            source = Path(receipt.artifact_root)
            destination = temporary / "campaigns" / scope
            _copy_tree(source, destination)
            journal = Path(receipt.journal_path)
            if journal != source / "journal.jsonl" or not (destination / "journal.jsonl").is_file():
                raise ValueError("receipt journal must bind its campaign root")
            frozen_receipt = replace(receipt, artifact_root=_relative(destination.relative_to(temporary)), journal_path=_relative((destination / "journal.jsonl").relative_to(temporary)))
            _write(temporary / _receipt_path(receipt), receipt_bytes(frozen_receipt))
        _copy_closure_source(temporary, config)
        _chronology(temporary, receipts)
        digest = _manifest(temporary)
        _readonly(temporary)
        os.replace(temporary, root)
        return FrozenCampaign(root, digest)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def thawable_mode(path: Path) -> int:
    return os.stat(path).st_mode
