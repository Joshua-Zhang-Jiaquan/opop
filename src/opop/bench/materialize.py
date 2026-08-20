"""Registry-driven instance materialization for every CO/IP campaign family.

Plan task 19: the single dispatch layer that turns a sealed registry split into
ready-to-run :class:`~opop.model.ir.MILP` objects for **every** registered
benchmark source — replacing the former synthetic-only driver path. Covered
sources:

=================  ============================================================
Source             Loader
=================  ============================================================
``synthetic``      Phase-1 catalog recipes (:mod:`opop.bench.sources.phase1_set`)
``miplib2017``     checksum-verified MIPLIB 2017 subset (cache / download)
``dmiplib``        Distributional MIPLIB ``test.csv`` rows (cache / download)
``milpbench``      MILPBench knapsack instances (cache / download)
``tsplib`` …       the six classic-CO families (committed fixtures, sha256-locked)
``qplib``          committed MIQP/MIQCP fixtures (sha256-locked)
``modeling_agent`` cleaned NL4Opt / OptiBench datasets (sha256-locked)
=================  ============================================================

Integrity invariants (all fail with a typed :class:`MaterializationError`):

* a held-out split (``test`` / ``ood_test``) is refused without the one-shot
  entitlement (``one_shot_final=True``) — :class:`SplitEntitlementError`;
* the registry's ``split_manifest.lock`` must verify;
* two entries contributing to the same batch may not share a ``leakage_group``
  (:class:`DuplicateLeakageGroupError`);
* an unapproved entry ``license`` is refused (:class:`LicenseRejectedError`);
* a registry source with no loader is refused (:class:`MissingAdapterError`);
* a committed fixture whose bytes no longer match its recorded SHA-256 is
  refused (:class:`ChecksumMismatchError`);
* an instance id no loader knows is refused (:class:`UnknownInstanceError`).

Availability failures are NOT raised: an uncached network instance with
downloads disabled is *declared* as a :class:`BlockedInstance` outcome, so a
dry materialization covers every registered source with a supported/blocked
verdict (:attr:`MaterializationReport.source_outcomes`).

Every materialized IR is renamed to its registry ``instance_id`` so the id
journaled during a run matches the split manifest exactly (the leakage audit's
contract), and each :class:`MaterializedInstance` binds that id to its split /
family / source / problem-type / leakage-group / license metadata.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path

from opop.bench.classic import CLASSIC_FIXTURES
from opop.bench.classic import load_instance as load_classic_instance
from opop.bench.classic.catalog import ClassicFixture
from opop.bench.registry import (
    BenchmarkEntry,
    BenchmarkRegistry,
    RegistryError,
)
from opop.bench.sources.distributional import (
    DMiplibChecksumError,
    DMiplibDownloadError,
    DMiplibError,
    distribution_by_id,
    load_distribution_instance,
)
from opop.bench.sources.milpbench import (
    MilpbenchChecksumError,
    MilpbenchDownloadError,
    MilpbenchError,
)
from opop.bench.sources.milpbench import (
    instance_by_id as milpbench_instance_by_id,
)
from opop.bench.sources.milpbench import (
    load_instance as load_milpbench_instance,
)
from opop.bench.sources.miplib import (
    MiplibChecksumError,
    MiplibDownloadError,
    MiplibError,
    load_miplib_instance,
    sha256_file,
)
from opop.bench.sources.miplib import (
    instance_by_name as miplib_instance_by_name,
)
from opop.bench.sources.modeling_agents import (
    MODELING_CATALOG,
    ModelingDataset,
    load_modeling_items,
)
from opop.bench.sources.phase1_set import (
    PHASE1_CATALOG,
    REGISTRY_PATH,
    Recipe,
)
from opop.bench.sources.phase1_set import (
    materialize as materialize_recipe,
)
from opop.bench.sources.qplib import QPLIB_FIXTURES, QplibFixture, load_qplib
from opop.model.ir import MILP

__all__ = [
    "APPROVED_LICENSES",
    "BLOCKED_DOWNLOAD_DISABLED",
    "BLOCKED_DOWNLOAD_FAILED",
    "BlockedInstance",
    "ChecksumMismatchError",
    "DuplicateLeakageGroupError",
    "LicenseRejectedError",
    "MaterializationError",
    "MaterializationReport",
    "MaterializedInstance",
    "MissingAdapterError",
    "SplitEntitlementError",
    "UnknownInstanceError",
    "materialize_split",
]

#: Repository root (``src/opop/bench/materialize.py`` -> three parents up).
_REPO_ROOT = Path(__file__).resolve().parents[3]

#: Default committed-fixture root (``tests/bench/fixtures``).
DEFAULT_FIXTURES_DIR: Path = _REPO_ROOT / "tests" / "bench" / "fixtures"

#: Licenses the campaign is allowed to serve (every committed registry family).
APPROVED_LICENSES: frozenset[str] = frozenset(
    {
        "MIT",
        "MIPLIB2017-public",
        "CC-BY-4.0",
        "Apache-2.0",
        "TSPLIB",
        "CVRPLIB",
        "OR-Library",
        "JSPLIB",
        "MaxSAT-Evaluations",
        "Gset/BiqMac",
    }
)

#: Blocked-outcome reason: the instance is uncached and downloads are disabled.
BLOCKED_DOWNLOAD_DISABLED = "download_disabled"
#: Blocked-outcome reason: a download was attempted and failed.
BLOCKED_DOWNLOAD_FAILED = "download_failed"

#: Registry sources served from committed offline fixtures (sha256-locked).
_CLASSIC_SOURCES: frozenset[str] = frozenset(
    {"tsplib", "cvrplib", "or-library", "jsplib", "maxsat", "maxcut"}
)

#: Every registry source with a registered materialization loader.
_KNOWN_SOURCES: frozenset[str] = (
    _CLASSIC_SOURCES
    | frozenset({"synthetic", "miplib2017", "dmiplib", "milpbench", "qplib", "modeling_agent"})
)

_RECIPE_BY_ID: Mapping[str, Recipe] = {recipe.id: recipe for recipe in PHASE1_CATALOG}
_CLASSIC_BY_ID: Mapping[str, ClassicFixture] = {fx.id: fx for fx in CLASSIC_FIXTURES}
_QPLIB_BY_ID: Mapping[str, QplibFixture] = {fx.id: fx for fx in QPLIB_FIXTURES}
_MODELING_BY_ID: Mapping[str, ModelingDataset] = {
    item_id: dataset for dataset in MODELING_CATALOG for item_id in dataset.item_ids
}


# ---------------------------------------------------------------------------
# Typed failures
# ---------------------------------------------------------------------------
class MaterializationError(Exception):
    """Base class for registry-driven materialization failures."""


class SplitEntitlementError(MaterializationError):
    """Unknown split, or a held-out split requested without one-shot mode."""


class DuplicateLeakageGroupError(MaterializationError):
    """Two entries contributing to the same batch share a ``leakage_group``."""


class LicenseRejectedError(MaterializationError):
    """An entry's license is not in :data:`APPROVED_LICENSES`."""


class MissingAdapterError(MaterializationError):
    """A registry source has no registered materialization loader."""


class UnknownInstanceError(MaterializationError):
    """An instance id is not known to its family's loader catalog."""


class ChecksumMismatchError(MaterializationError):
    """A committed fixture's bytes no longer match its recorded SHA-256."""


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class MaterializedInstance:
    """One materialized instance with its registry identity bound to the IR.

    Attributes:
        instance_id: Registry instance id (also ``ir.name``).
        split: Split the instance was materialized from.
        family: Registry entry (family) name.
        source: Registry source tag (``synthetic`` / ``miplib2017`` / ...).
        problem_type: Entry's problem-class tag (``MILP`` / ``TSP`` / ...).
        leakage_group: Entry's leakage group (the leakage-audit key).
        license: Entry's license tag (approved by :data:`APPROVED_LICENSES`).
        ir: The materialized model, renamed to ``instance_id``.
    """

    instance_id: str
    split: str
    family: str
    source: str
    problem_type: str
    leakage_group: str
    license: str
    ir: MILP


@dataclass(frozen=True, slots=True)
class BlockedInstance:
    """A declared (non-fatal) unavailability outcome for one instance.

    Attributes:
        instance_id: Registry instance id.
        split: Split the instance belongs to.
        family: Registry entry (family) name.
        source: Registry source tag.
        reason: Typed outcome code (:data:`BLOCKED_DOWNLOAD_DISABLED` /
            :data:`BLOCKED_DOWNLOAD_FAILED`).
        detail: Human-readable cause (the loader's error message).
    """

    instance_id: str
    split: str
    family: str
    source: str
    reason: str
    detail: str


@dataclass(frozen=True, slots=True)
class MaterializationReport:
    """The complete outcome of one :func:`materialize_split` call.

    Attributes:
        split: The split that was materialized.
        one_shot_final: Whether the one-shot entitlement was consumed.
        instances: Supported instances, in registry order.
        blocked: Declared-blocked instances, in registry order.
    """

    split: str
    one_shot_final: bool
    instances: tuple[MaterializedInstance, ...]
    blocked: tuple[BlockedInstance, ...]

    @property
    def by_id(self) -> dict[str, MILP]:
        """Materialized IRs keyed by registry instance id."""
        return {m.instance_id: m.ir for m in self.instances}

    @property
    def source_outcomes(self) -> dict[str, str]:
        """Per-source declared outcome: ``supported`` / ``blocked`` / ``mixed``.

        Every source with at least one instance in the batch appears, so a dry
        materialization covers every registered source it touched.
        """
        supported: dict[str, int] = {}
        blocked: dict[str, int] = {}
        for m in self.instances:
            supported[m.source] = supported.get(m.source, 0) + 1
        for b in self.blocked:
            blocked[b.source] = blocked.get(b.source, 0) + 1
        outcomes: dict[str, str] = {}
        for source in sorted(set(supported) | set(blocked)):
            if source not in blocked:
                outcomes[source] = "supported"
            elif source not in supported:
                outcomes[source] = "blocked"
            else:
                outcomes[source] = "mixed"
        return outcomes


# ---------------------------------------------------------------------------
# Per-source loaders
# ---------------------------------------------------------------------------
def _require_fixture_sha256(path: Path, expected_sha256: str, instance_id: str) -> None:
    """Raise :class:`ChecksumMismatchError` unless ``path`` matches its recorded hash."""
    actual = sha256_file(path)
    expected = expected_sha256.split(":", 1)[-1].strip().lower()
    if actual.lower() != expected:
        raise ChecksumMismatchError(
            f"{instance_id}: fixture {path} sha256 {actual} != recorded {expected}"
        )


def _load_synthetic(instance_id: str) -> MILP:
    recipe = _RECIPE_BY_ID.get(instance_id)
    if recipe is None:
        raise UnknownInstanceError(
            f"synthetic instance {instance_id!r} has no Phase-1 catalog recipe"
        )
    return materialize_recipe(recipe)


def _load_classic(instance_id: str, *, fixtures_dir: Path) -> MILP:
    fixture = _CLASSIC_BY_ID.get(instance_id)
    if fixture is None:
        raise UnknownInstanceError(f"unknown classic-CO fixture id {instance_id!r}")
    path = fixtures_dir / "classic" / fixture.rel_path
    if not path.is_file():
        raise MaterializationError(f"{instance_id}: committed fixture missing at {path}")
    _require_fixture_sha256(path, fixture.sha256, instance_id)
    ir = load_classic_instance(fixture.family, str(path))
    return replace(ir, name=instance_id)


def _load_qplib(instance_id: str, *, fixtures_dir: Path) -> MILP:
    fixture = _QPLIB_BY_ID.get(instance_id)
    if fixture is None:
        raise UnknownInstanceError(f"unknown QPLIB fixture id {instance_id!r}")
    path = fixtures_dir / "qplib" / fixture.filename
    if not path.is_file():
        raise MaterializationError(f"{instance_id}: committed fixture missing at {path}")
    _require_fixture_sha256(path, fixture.sha256, instance_id)
    return replace(load_qplib(path), name=instance_id)


def _load_modeling(instance_id: str, *, fixtures_dir: Path) -> MILP:
    dataset = _MODELING_BY_ID.get(instance_id)
    if dataset is None:
        raise UnknownInstanceError(f"unknown modeling-agent item id {instance_id!r}")
    path = fixtures_dir / "modeling" / dataset.filename
    if not path.is_file():
        raise MaterializationError(f"{instance_id}: committed fixture missing at {path}")
    _require_fixture_sha256(path, dataset.sha256, instance_id)
    for item in load_modeling_items(path):
        if item.id == instance_id:
            return replace(item.ir, name=instance_id)
    raise UnknownInstanceError(
        f"{instance_id}: listed in the registry but absent from cleaned dataset "
        f"{dataset.entry_name!r}"
    )


def _dispatch(
    source: str,
    instance_id: str,
    *,
    fixtures_dir: Path,
    cache_dir: str | Path | None,
    allow_download: bool,
) -> MILP:
    """Route one instance to its family loader (raises typed errors)."""
    if source == "synthetic":
        return _load_synthetic(instance_id)
    if source == "miplib2017":
        try:
            inst = miplib_instance_by_name(instance_id)
        except MiplibError as exc:
            raise UnknownInstanceError(str(exc)) from exc
        return replace(
            load_miplib_instance(inst, cache_dir=cache_dir, allow_download=allow_download),
            name=instance_id,
        )
    if source == "dmiplib":
        try:
            dist = distribution_by_id(instance_id)
        except DMiplibError as exc:
            raise UnknownInstanceError(str(exc)) from exc
        return replace(
            load_distribution_instance(
                dist, index=0, cache_dir=cache_dir, allow_download=allow_download
            ),
            name=instance_id,
        )
    if source == "milpbench":
        try:
            inst_bench = milpbench_instance_by_id(instance_id)
        except MilpbenchError as exc:
            raise UnknownInstanceError(str(exc)) from exc
        return replace(
            load_milpbench_instance(inst_bench, cache_dir=cache_dir, allow_download=allow_download),
            name=instance_id,
        )
    if source in _CLASSIC_SOURCES:
        return _load_classic(instance_id, fixtures_dir=fixtures_dir)
    if source == "qplib":
        return _load_qplib(instance_id, fixtures_dir=fixtures_dir)
    if source == "modeling_agent":
        return _load_modeling(instance_id, fixtures_dir=fixtures_dir)
    raise MissingAdapterError(
        f"no materialization loader registered for source {source!r}; "
        f"known sources: {sorted(_KNOWN_SOURCES)}"
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def materialize_split(
    split: str,
    *,
    one_shot_final: bool = False,
    sources: tuple[str, ...] | None = None,
    registry_path: str | Path = REGISTRY_PATH,
    fixtures_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
    allow_download: bool = True,
) -> MaterializationReport:
    """Materialize every ``split`` instance the registry assigns, per source.

    Args:
        split: ``dev`` / ``validation`` / ``test`` / ``ood_test``.
        one_shot_final: The sealed one-shot entitlement; REQUIRED for held-out
            splits (``test`` / ``ood_test``).
        sources: Optional source filter (``None`` = every registered source).
        registry_path: Registry YAML whose lock must verify.
        fixtures_dir: Committed-fixture root (default ``tests/bench/fixtures``).
        cache_dir: Optional cache override forwarded to the network loaders
            (MIPLIB / D-MIPLIB / MILPBench; each otherwise uses its own default).
        allow_download: Allow on-demand downloads for uncached network
            instances; with ``False`` they are declared blocked instead.

    Returns:
        A :class:`MaterializationReport` whose ``instances`` carry the
        split/leakage metadata and whose ``blocked`` entries declare every
        unavailable instance with a typed reason.

    Raises:
        SplitEntitlementError: Unknown split, or held-out without one-shot.
        DuplicateLeakageGroupError: Two batch entries share a leakage group.
        LicenseRejectedError: An entry's license is unapproved.
        MissingAdapterError: A registered source has no loader.
        UnknownInstanceError: An instance id is unknown to its family.
        ChecksumMismatchError: A committed fixture drifted from its SHA-256.
        RegistryError: The registry schema or split lock fails to verify.
    """
    registry = BenchmarkRegistry.from_yaml(registry_path)
    registry.validate()
    registry.verify_lock()

    try:
        assignment = registry.get_split(split, one_shot_final=one_shot_final)
    except RegistryError as exc:
        raise SplitEntitlementError(str(exc)) from exc

    entries_by_name = {entry.name: entry for entry in registry.entries}
    contributing: list[BenchmarkEntry] = []
    seen: set[str] = set()
    for bench_name, _ in assignment:
        if bench_name not in seen:
            seen.add(bench_name)
            contributing.append(entries_by_name[bench_name])

    group_owner: dict[str, str] = {}
    for entry in contributing:
        owner = group_owner.get(entry.leakage_group)
        if owner is not None:
            raise DuplicateLeakageGroupError(
                f"leakage_group {entry.leakage_group!r} is declared by both "
                f"{owner!r} and {entry.name!r} in split {split!r}"
            )
        group_owner[entry.leakage_group] = entry.name

    for entry in contributing:
        if entry.license not in APPROVED_LICENSES:
            raise LicenseRejectedError(
                f"{entry.name}: license {entry.license!r} not approved; "
                f"approved: {sorted(APPROVED_LICENSES)}"
            )
        if entry.source not in _KNOWN_SOURCES:
            raise MissingAdapterError(
                f"{entry.name}: no materialization loader registered for source "
                f"{entry.source!r}; known sources: {sorted(_KNOWN_SOURCES)}"
            )

    fixtures = Path(fixtures_dir) if fixtures_dir is not None else DEFAULT_FIXTURES_DIR
    instances: list[MaterializedInstance] = []
    blocked: list[BlockedInstance] = []
    for bench_name, instance_id in assignment:
        entry = entries_by_name[bench_name]
        if sources is not None and entry.source not in sources:
            continue
        try:
            ir = _dispatch(
                entry.source,
                instance_id,
                fixtures_dir=fixtures,
                cache_dir=cache_dir,
                allow_download=allow_download,
            )
        except (MiplibChecksumError, DMiplibChecksumError, MilpbenchChecksumError) as exc:
            raise ChecksumMismatchError(f"{instance_id}: {exc}") from exc
        except (MiplibDownloadError, DMiplibDownloadError, MilpbenchDownloadError) as exc:
            blocked.append(
                BlockedInstance(
                    instance_id, split, entry.name, entry.source, BLOCKED_DOWNLOAD_FAILED, str(exc)
                )
            )
            continue
        except (MiplibError, DMiplibError, MilpbenchError) as exc:
            reason = BLOCKED_DOWNLOAD_DISABLED if not allow_download else BLOCKED_DOWNLOAD_FAILED
            blocked.append(
                BlockedInstance(instance_id, split, entry.name, entry.source, reason, str(exc))
            )
            continue
        instances.append(
            MaterializedInstance(
                instance_id=instance_id,
                split=split,
                family=entry.name,
                source=entry.source,
                problem_type=entry.problem_type,
                leakage_group=entry.leakage_group,
                license=entry.license,
                ir=ir,
            )
        )
    return MaterializationReport(
        split=split,
        one_shot_final=one_shot_final,
        instances=tuple(instances),
        blocked=tuple(blocked),
    )
