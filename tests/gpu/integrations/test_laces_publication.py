from __future__ import annotations

import os
import stat
import sys
from pathlib import Path

import pytest

import opop.gpu.integrations.laces_publication as publication
from opop.gpu.integrations.laces_publication import (
    DestinationCollisionError,
    PackageMissingError,
    PublicationRequest,
    PublicationResult,
    WorkerExitedError,
    WorkerInvocation,
    WorkerTimedOutError,
    run_publication_lifecycle,
)


def _worker(source: str) -> WorkerInvocation:
    return WorkerInvocation((sys.executable, "-c", source), timeout_seconds=0.2)


def _write_package() -> str:
    return 'from pathlib import Path; Path("package").mkdir(); Path("package/marker").write_text("ok")'


def _request(destination: Path, worker: WorkerInvocation) -> PublicationRequest:
    return PublicationRequest(destination=destination, worker=worker, validator=lambda package: None)


def _assert_no_staging(destination: Path) -> None:
    assert not list(destination.parent.glob(f".{destination.name}.staging-*"))


def test_lifecycle_simulation_publishes_validated_package_without_staging_residue(tmp_path: Path) -> None:
    # Given a controlled worker simulation and a validator that observes its package.
    destination = tmp_path / "final"
    validated: list[Path] = []
    staging_modes: list[int] = []

    def validate(package: Path) -> None:
        validated.append(package)
        staging_modes.append(stat.S_IMODE(package.parent.stat().st_mode))
        assert (package / "marker").read_text(encoding="utf-8") == "ok"

    request = PublicationRequest(
        destination=destination,
        worker=_worker(_write_package()),
        validator=validate,
    )

    # When the lifecycle runs the controlled launcher simulation, not a sandbox proof.
    result = run_publication_lifecycle(request)

    # Then validation preceded an atomic publication and the private staging root is gone.
    assert isinstance(result, PublicationResult)
    assert result.destination == destination
    assert (destination / "marker").read_text(encoding="utf-8") == "ok"
    assert len(validated) == 1
    assert validated[0].name == "package"
    if os.name != "nt":
        assert staging_modes == [0o700]
    _assert_no_staging(destination)


def test_lifecycle_preserves_destination_when_publication_races(tmp_path: Path) -> None:
    # Given a destination that appears after a controlled worker has staged its package.
    destination = tmp_path / "final"

    def race(staging: publication.StagingRoot, _worker: WorkerInvocation) -> publication.WorkerResult:
        staging.package.mkdir()
        (staging.package / "marker").write_text("new", encoding="utf-8")
        destination.mkdir()
        (destination / "marker").write_text("original", encoding="utf-8")
        return publication.WorkerResult("", "", 0)

    request = PublicationRequest(
        destination=destination,
        worker=_worker(_write_package()),
        validator=lambda package: None,
        launcher=race,
    )

    # When a completed worker tries to publish its package.
    with pytest.raises(DestinationCollisionError):
        run_publication_lifecycle(request)

    # Then no existing destination data is overwritten and staging is removed.
    assert (destination / "marker").read_text(encoding="utf-8") == "original"
    _assert_no_staging(destination)


def test_lifecycle_reports_captured_output_when_worker_exits_nonzero(tmp_path: Path) -> None:
    # Given a controlled worker simulation that emits both streams and fails.
    request = _request(
        tmp_path / "final",
        _worker('import sys; print("worker-out"); print("worker-err", file=sys.stderr); sys.exit(7)'),
    )

    # When the lifecycle runs it.
    with pytest.raises(WorkerExitedError) as raised:
        run_publication_lifecycle(request)

    # Then the typed failure retains status and bounded captured output.
    assert raised.value.returncode == 7
    assert raised.value.stdout == "worker-out\n"
    assert raised.value.stderr == "worker-err\n"
    _assert_no_staging(request.destination)


def test_lifecycle_times_out_with_captured_output_and_no_residue(tmp_path: Path) -> None:
    # Given a worker whose execution exceeds its bounded timeout.
    worker = WorkerInvocation((sys.executable, "-u", "-c", 'import time; print("started", flush=True); time.sleep(2)'), 0.3)
    request = _request(tmp_path / "final", worker)

    # When the lifecycle runs it.
    with pytest.raises(WorkerTimedOutError) as raised:
        run_publication_lifecycle(request)

    # Then the timeout and observed output are retained and nothing is published.
    assert raised.value.timeout_seconds == 0.3
    assert raised.value.stdout == "started\n"
    assert not request.destination.exists()
    _assert_no_staging(request.destination)


def test_lifecycle_rejects_worker_output_without_package(tmp_path: Path) -> None:
    # Given a successful worker that does not create the required package child.
    request = _request(tmp_path / "final", _worker('print("no package")'))

    # When publication checks the staging contract.
    with pytest.raises(PackageMissingError):
        run_publication_lifecycle(request)

    # Then neither final output nor partial staging remains.
    assert not request.destination.exists()
    _assert_no_staging(request.destination)


def test_lifecycle_cleans_up_when_package_validation_rejects_output(tmp_path: Path) -> None:
    # Given a worker package rejected by the required validation callback.
    request = PublicationRequest(
        destination=tmp_path / "final",
        worker=_worker(_write_package()),
        validator=lambda package: (_ for _ in ()).throw(publication.PublicationFailedError("invalid package")),
    )

    # When validation runs before publication.
    with pytest.raises(publication.PublicationFailedError, match="invalid package"):
        run_publication_lifecycle(request)

    # Then rejected data never reaches the final destination and staging is removed.
    assert not request.destination.exists()
    _assert_no_staging(request.destination)


def test_lifecycle_cleans_up_when_publication_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Given a valid staged package and a publisher that cannot complete.
    request = _request(tmp_path / "final", _worker(_write_package()))

    def fail_publish(staged: Path, destination: Path) -> None:
        raise publication.PublicationFailedError("simulated publication failure")

    monkeypatch.setattr(publication, "publish_no_replace", fail_publish)

    # When the lifecycle reaches publication.
    with pytest.raises(publication.PublicationFailedError, match="simulated publication failure"):
        run_publication_lifecycle(request)

    # Then publication failure leaves no final, partial, or staging package.
    assert not request.destination.exists()
    _assert_no_staging(request.destination)


def test_lifecycle_can_retry_after_worker_failure(tmp_path: Path) -> None:
    # Given a first worker that fails before package creation.
    destination = tmp_path / "final"
    with pytest.raises(WorkerExitedError):
        run_publication_lifecycle(_request(destination, _worker("import sys; sys.exit(1)")))

    # When a fresh lifecycle retries with a successful worker.
    result = run_publication_lifecycle(_request(destination, _worker(_write_package())))

    # Then the retry publishes normally without leftovers from its failed predecessor.
    assert result.destination == destination
    assert (destination / "marker").read_text(encoding="utf-8") == "ok"
    _assert_no_staging(destination)


def test_lifecycle_cleans_up_after_repeated_interruptions(tmp_path: Path) -> None:
    # Given a launcher simulation repeatedly interrupted before it can produce a package.
    destination = tmp_path / "final"

    def interrupt(_staging: publication.StagingRoot, _worker: WorkerInvocation) -> publication.WorkerResult:
        raise KeyboardInterrupt

    request = PublicationRequest(
        destination=destination,
        worker=_worker(_write_package()),
        validator=lambda package: None,
        launcher=interrupt,
    )

    # When each lifecycle invocation is interrupted.
    for _ in range(2):
        with pytest.raises(KeyboardInterrupt):
            run_publication_lifecycle(request)

    # Then interruption cannot leave final, partial, or staging output behind.
    assert not destination.exists()
    _assert_no_staging(destination)
