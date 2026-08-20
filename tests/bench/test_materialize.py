"""Tests for registry-driven benchmark materialization (plan task 19).

Offline-only coverage of :func:`opop.bench.materialize.materialize_split`:

* happy path — every offline-capable family (synthetic, committed classic-CO
  fixtures, QPLIB fixtures, cleaned modeling-agent datasets) materializes with
  its instance id bound to split / leakage metadata (``ir.name == instance_id``);
* held-out splits refuse without the one-shot entitlement (typed);
* a tampered committed fixture fails the content checksum (typed);
* an unknown registry source (no loader adapter), an unapproved license, a
  duplicate leakage group within the batch, an unknown instance id, and a
  broken split lock each fail typed;
* unavailable network instances are DECLARED blocked (not raised) so a dry
  materialization covers every registered source with a supported/blocked
  outcome.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import yaml

from opop.bench.materialize import (
    BLOCKED_DOWNLOAD_DISABLED,
    ChecksumMismatchError,
    DuplicateLeakageGroupError,
    LicenseRejectedError,
    MissingAdapterError,
    SplitEntitlementError,
    UnknownInstanceError,
    materialize_split,
)
from opop.bench.registry import BenchmarkRegistry, LockMismatchError

#: The repo's committed fixture root (classic / qplib / modeling).
_REPO_ROOT = Path(__file__).resolve().parents[2]
_FIXTURES = _REPO_ROOT / "tests" / "bench" / "fixtures"

#: Phase-1 dev MIPLIB ids (from the committed registry).
_MIPLIB_DEV_IDS = frozenset(
    {
        "flugpl",
        "markshare_4_0",
        "markshare_5_0",
        "enlight_hard",
        "noswot",
        "pk1",
        "neos5",
        "gen-ip054",
    }
)


def _entry(**overrides: object) -> dict[str, object]:
    """A schema-valid registry entry dict; ``overrides`` replace fields."""
    entry: dict[str, object] = {
        "name": "tmp_fam",
        "problem_type": "MILP",
        "source": "synthetic",
        "split": {"dev": ["synth_set_cover_000"]},
        "license": "MIT",
        "instance_count": 1,
        "time_limit_sec": 30,
        "baseline_set": "scip_default",
        "leakage_group": "tmp_fam",
        "checksum": "sha256:" + "0" * 64,
        "phase": 1,
        "thesis": "T1",
    }
    entry.update(overrides)
    return entry


def _write_sealed_registry(tmp_path: Path, entries: list[dict[str, object]]) -> Path:
    """Write ``registry.yaml`` from ``entries`` and seal its split lock."""
    reg = tmp_path / "registry.yaml"
    reg.write_text(yaml.safe_dump({"benchmarks": entries}), encoding="utf-8")
    BenchmarkRegistry.from_yaml(reg).seal()
    return reg


# ---------------------------------------------------------------------------
# Happy path: free split (synthetic) + declared blocked network instances
# ---------------------------------------------------------------------------
def test_free_split_materializes_synthetic_with_metadata() -> None:
    report = materialize_split("dev", allow_download=False)

    assert report.split == "dev"
    assert report.one_shot_final is False

    synthetic = [m for m in report.instances if m.source == "synthetic"]
    assert len(synthetic) == 21  # 7 dev each: set_cover / knapsack / facility
    for m in synthetic:
        assert m.split == "dev"
        assert m.problem_type == "MILP"
        assert m.leakage_group == m.family
        assert m.ir.name == m.instance_id  # id bound to the IR (leakage audit)
    assert {m.instance_id for m in synthetic} >= {"synth_set_cover_000", "synth_knapsack_000"}

    # Every Phase-1 MIPLIB dev instance is either materialised (cached) or
    # declared blocked with the typed download-disabled reason — never silent.
    for inst_id in _MIPLIB_DEV_IDS:
        materialised = any(
            m.instance_id == inst_id and m.source == "miplib2017" for m in report.instances
        )
        blocked = any(
            b.instance_id == inst_id and b.reason == BLOCKED_DOWNLOAD_DISABLED
            for b in report.blocked
        )
        assert materialised != blocked, f"{inst_id}: expected exactly one outcome"

    # by_id exposes the IRs keyed by registry instance id.
    by_id = report.by_id
    assert set(by_id) == {m.instance_id for m in report.instances}
    assert by_id["synth_set_cover_000"].name == "synth_set_cover_000"


def test_source_filter_restricts_families() -> None:
    report = materialize_split("dev", sources=("synthetic",), allow_download=False)
    assert {m.source for m in report.instances} == {"synthetic"}
    assert report.blocked == ()
    assert len(report.instances) == 21


# ---------------------------------------------------------------------------
# Happy path: held-out families with the one-shot entitlement (offline)
# ---------------------------------------------------------------------------
def test_held_out_materializes_committed_families_one_shot() -> None:
    report = materialize_split("test", one_shot_final=True, allow_download=False)
    assert report.one_shot_final is True

    by_family: dict[str, list] = {}
    for m in report.instances:
        by_family.setdefault(m.family, []).append(m)

    # Two committed fixtures per classic family materialise offline.
    for family, problem_type in (
        ("classic_tsp", "TSP"),
        ("classic_cvrp", "CVRP"),
        ("classic_orlib_scp", "SCP"),
        ("classic_jsp", "JSP"),
        ("classic_maxsat", "MaxSAT"),
        ("classic_maxcut", "MaxCut"),
    ):
        items = by_family[family]
        assert len(items) == 2, f"{family}: expected 2 fixtures"
        for m in items:
            assert m.split == "test"
            assert m.problem_type == problem_type
            assert m.ir.name == m.instance_id

    # MaxCut is QUBO-shaped: the quadratic layer survives materialisation.
    assert by_family["classic_maxcut"][0].ir.quadratic is not None

    # QPLIB MIQP/MIQCP + cleaned modeling-agent datasets (NL4Opt/OptiBench).
    assert {m.instance_id for m in by_family["qplib_miqcp_tiny"]} == {"qplib/ball_miqcp"}
    assert {m.instance_id for m in by_family["qplib_miqp_tiny"]} == {"qplib/box_miqp"}
    assert {m.instance_id for m in by_family["modeling_nl4opt_cleaned"]} == {
        "nl4opt/production",
        "nl4opt/diet",
    }
    assert {m.instance_id for m in by_family["modeling_optibench_cleaned"]} == {
        "optibench/portfolio_miqp",
        "optibench/design_minlp",
    }

    # Every registered source present in the split declares an outcome.
    outcomes = report.source_outcomes
    assert outcomes["tsplib"] == "supported"
    assert outcomes["dmiplib"] == "blocked"  # nothing cached offline
    assert outcomes["miplib2017"] in {"supported", "mixed", "blocked"}


# ---------------------------------------------------------------------------
# Split entitlement (typed refusals)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("split", ["test", "ood_test"])
def test_held_out_split_requires_one_shot(split: str) -> None:
    with pytest.raises(SplitEntitlementError, match="one_shot_final"):
        materialize_split(split)


def test_unknown_split_rejected() -> None:
    with pytest.raises(SplitEntitlementError, match="unknown split"):
        materialize_split("nonsense")


def test_broken_lock_rejected(tmp_path: Path) -> None:
    reg = _write_sealed_registry(tmp_path, [_entry()])
    (tmp_path / "split_manifest.lock").write_text(
        json.dumps({"hash": "f" * 64, "algorithm": "sha256"}) + "\n", encoding="utf-8"
    )
    with pytest.raises(LockMismatchError, match="lock"):
        materialize_split("dev", registry_path=reg)


# ---------------------------------------------------------------------------
# Integrity failures (typed)
# ---------------------------------------------------------------------------
def test_tampered_fixture_checksum_rejected(tmp_path: Path) -> None:
    fixtures = tmp_path / "fixtures"
    shutil.copytree(_FIXTURES / "classic", fixtures / "classic")
    tampered = fixtures / "classic" / "tsp" / "tiny4.tsp"
    tampered.write_text(tampered.read_text(encoding="utf-8") + "\n! tampered\n", encoding="utf-8")

    with pytest.raises(ChecksumMismatchError, match="classic/tsp/tiny4"):
        materialize_split(
            "test",
            one_shot_final=True,
            sources=("tsplib",),
            fixtures_dir=fixtures,
            allow_download=False,
        )


def test_unknown_source_raises_missing_adapter(tmp_path: Path) -> None:
    reg = _write_sealed_registry(
        tmp_path,
        [_entry(name="ghost_fam", source="gurobi-magic", split={"dev": ["ghost_000"]})],
    )
    with pytest.raises(MissingAdapterError, match="gurobi-magic"):
        materialize_split("dev", registry_path=reg)


def test_unapproved_license_rejected(tmp_path: Path) -> None:
    reg = _write_sealed_registry(
        tmp_path,
        [_entry(name="proprietary_fam", license="PROPRIETARY-NO-REDIST")],
    )
    with pytest.raises(LicenseRejectedError, match="PROPRIETARY-NO-REDIST"):
        materialize_split("dev", registry_path=reg)


def test_duplicate_leakage_group_rejected(tmp_path: Path) -> None:
    reg = _write_sealed_registry(
        tmp_path,
        [
            _entry(name="fam_a", leakage_group="shared_group"),
            _entry(
                name="fam_b",
                leakage_group="shared_group",
                split={"dev": ["synth_knapsack_000"]},
            ),
        ],
    )
    with pytest.raises(DuplicateLeakageGroupError, match="shared_group"):
        materialize_split("dev", registry_path=reg)


def test_unknown_instance_id_rejected(tmp_path: Path) -> None:
    reg = _write_sealed_registry(
        tmp_path,
        [_entry(name="lonely_fam", split={"dev": ["synth_does_not_exist"]})],
    )
    with pytest.raises(UnknownInstanceError, match="synth_does_not_exist"):
        materialize_split("dev", registry_path=reg)


# ---------------------------------------------------------------------------
# Blocked outcomes are declared, not raised
# ---------------------------------------------------------------------------
def test_uncached_network_instances_declared_blocked() -> None:
    report = materialize_split(
        "ood_test",
        one_shot_final=True,
        sources=("dmiplib", "milpbench"),
        allow_download=False,
    )
    assert report.instances == ()
    assert len(report.blocked) == 15  # 10 dmiplib + 5 milpbench rows in ood_test
    for b in report.blocked:
        assert b.reason == BLOCKED_DOWNLOAD_DISABLED
        assert b.split == "ood_test"
        assert b.detail
    assert report.source_outcomes == {"dmiplib": "blocked", "milpbench": "blocked"}
