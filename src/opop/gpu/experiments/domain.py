from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from typing import Final

from opop.gpu.search.domain import Counters


class ConfigError(ValueError):
    pass


class Method(StrEnum):
    FULL_AUTORESEARCH = "full_autoresearch"
    FULL_NO_AUTORESEARCH = "full_no_autoresearch"
    ANALYTICAL_ONLY = "analytical_only"
    NUMERICAL_ONLY = "numerical_only"
    FLAT_EVOLUTION = "flat_evolution"
    RANDOM_SEARCH = "random_search"
    TRITON_AUTOTUNE = "triton_autotune"


ENTITLEMENTS: Final[tuple[int, int, int, int, int, int]] = (192, 96, 48, 24, 8, 3600)
SEEDS: Final[tuple[int, int, int]] = (17, 29, 43)


@dataclass(frozen=True, slots=True)
class TuningManifest:
    suite: str
    public_hash: str
    final_records_included: bool


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    methods: tuple[Method, ...]
    seeds: tuple[int, ...]
    fixture_families: tuple[str, ...]
    architectures: tuple[str, ...]
    task17_budgets: tuple[int, int, int, int, int, int]
    tuning_manifest: TuningManifest
    task21_evidence_path: Path
    final_results_path: Path | None = None
    source_path: Path | None = None


@dataclass(frozen=True, slots=True)
class CampaignReceipt:
    method: Method
    seed: int
    operation_family: str
    architecture: str
    entitlements: tuple[int, int, int, int, int, int]
    unused: tuple[float, float, float, float, float, float]
    counters: Counters
    stop_reason: str
    proposal_count: int
    stage_count: int
    failures: tuple[str, ...]
    replay_hash: str
    incumbent: str | None
    component_trace: tuple[str, ...]
    artifact_root: str
    journal_path: str
    task21_receipt_hash: str | None
    task21_selected_policy: str | None


@dataclass(frozen=True, slots=True)
class DoneClaim:
    receipt_count: int
    receipt_hash: str


def _mapping(path: Path) -> dict[str, object]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ConfigError(f"cannot parse config: {path}") from error
    if not isinstance(raw, dict):
        raise ConfigError("config must be a mapping")
    return raw


def _strings(value: object, field: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ConfigError(f"{field} must be a string list")
    return tuple(value)


def _integers(value: object, field: str) -> tuple[int, ...]:
    if not isinstance(value, list) or not all(isinstance(item, int) and not isinstance(item, bool) for item in value):
        raise ConfigError(f"{field} must be an integer list")
    return tuple(value)


def parse_tuning_manifest(raw: object) -> TuningManifest:
    if not isinstance(raw, dict) or set(raw) != {"suite", "public_hash", "final_records_included"}:
        raise ConfigError("invalid tuning manifest fields")
    suite, public_hash, final = raw["suite"], raw["public_hash"], raw["final_records_included"]
    if suite != "tuning" or not isinstance(public_hash, str) or final is not False:
        raise ConfigError("final, held-out, vault, or executable records are forbidden")
    if len(public_hash) != 64 or any(char not in "0123456789abcdef" for char in public_hash):
        raise ConfigError("tuning manifest hash is invalid")
    return TuningManifest(suite, public_hash, final)


def _task21_path(path: Path, raw: object) -> Path:
    if raw is None:
        return Path(__file__).with_name("task21_outer_receipt.json")
    if not isinstance(raw, str) or not raw:
        raise ConfigError("task21_evidence_path must be a nonblank path")
    return (path.parent / raw).resolve()


def _final_results_path(path: Path, raw: object) -> Path | None:
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw:
        raise ConfigError("final_results_path must be a nonblank path")
    return (path.parent / raw).resolve()


def load_config(path: Path) -> ExperimentConfig:
    raw = _mapping(path)
    required = {"methods", "seeds", "fixture_families", "architectures", "task17_budgets", "tuning_manifest"}
    if not required <= set(raw) or set(raw) - (required | {"task21_evidence_path", "final_results_path"}):
        raise ConfigError("unknown or missing config keys")
    try:
        methods = tuple(Method(item) for item in _strings(raw["methods"], "methods"))
    except ValueError as error:
        raise ConfigError("unknown method") from error
    if methods != tuple(Method) or _integers(raw["seeds"], "seeds") != SEEDS or _integers(raw["task17_budgets"], "task17_budgets") != ENTITLEMENTS:
        raise ConfigError("methods, seeds, or Task17 budgets differ from preregistration")
    families, architectures = _strings(raw["fixture_families"], "fixture_families"), _strings(raw["architectures"], "architectures")
    if not families or not architectures:
        raise ConfigError("campaign matrix cannot be empty")
    return ExperimentConfig(methods, SEEDS, families, architectures, ENTITLEMENTS, parse_tuning_manifest(raw["tuning_manifest"]), _task21_path(path, raw.get("task21_evidence_path")), _final_results_path(path, raw.get("final_results_path")), path.resolve())


def default_config() -> ExperimentConfig:
    return ExperimentConfig(tuple(Method), SEEDS, ("matmul",), ("h100",), ENTITLEMENTS, TuningManifest("tuning", "0" * 64, False), Path(__file__).with_name("task21_outer_receipt.json"))


def run_campaigns(config: ExperimentConfig | None = None) -> tuple[CampaignReceipt, ...]:
    from .campaign import run_all

    return run_all(default_config() if config is None else config)


def receipt_bytes(receipt: CampaignReceipt) -> bytes:
    return (json.dumps(asdict(receipt), default=str, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


def done_claim(receipts: tuple[CampaignReceipt, ...]) -> DoneClaim:
    if not receipts or any(not Path(receipt.journal_path).is_file() or not receipt.replay_hash for receipt in receipts):
        raise ConfigError("campaign receipts are not replay-backed")
    return DoneClaim(len(receipts), hashlib.sha256(b"".join(receipt_bytes(receipt) for receipt in receipts)).hexdigest())
