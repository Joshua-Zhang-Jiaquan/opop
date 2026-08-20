from __future__ import annotations

import ctypes
import errno
import os
import shutil
import subprocess
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Final

_AT_FDCWD: Final = -100
_RENAME_NOREPLACE: Final = 1
STAGING_ROOT_PLACEHOLDER: Final = "__OPOP_STAGING_ROOT__"


class PublicationError(Exception):
    pass


@dataclass(frozen=True, slots=True)
class DestinationCollisionError(PublicationError):
    destination: Path

    def __str__(self) -> str:
        return f"sealed output destination already exists: {self.destination}"


@dataclass(frozen=True, slots=True)
class PackageMissingError(PublicationError):
    package: Path

    def __str__(self) -> str:
        return f"worker did not produce required package: {self.package}"


@dataclass(frozen=True, slots=True)
class PublicationFailedError(PublicationError):
    detail: str

    def __str__(self) -> str:
        return f"no-replace publication failed: {self.detail}"


@dataclass(frozen=True, slots=True)
class WorkerExitedError(PublicationError):
    returncode: int
    stdout: str
    stderr: str

    def __str__(self) -> str:
        return f"worker exited with status {self.returncode}"


@dataclass(frozen=True, slots=True)
class WorkerTimedOutError(PublicationError):
    timeout_seconds: float
    stdout: str
    stderr: str

    def __str__(self) -> str:
        return f"worker exceeded timeout of {self.timeout_seconds} seconds"


@dataclass(frozen=True, slots=True)
class InvalidPublicationRequestError(PublicationError):
    detail: str

    def __str__(self) -> str:
        return f"invalid publication request: {self.detail}"


@dataclass(frozen=True, slots=True)
class StagingRoot:
    root: Path

    @property
    def package(self) -> Path:
        return self.root / "package"


@dataclass(frozen=True, slots=True)
class WorkerInvocation:
    command: tuple[str, ...]
    timeout_seconds: float

    def __post_init__(self) -> None:
        if not self.command:
            raise InvalidPublicationRequestError("worker command must not be empty")
        if self.timeout_seconds <= 0:
            raise InvalidPublicationRequestError("worker timeout must be positive")


@dataclass(frozen=True, slots=True)
class WorkerResult:
    stdout: str
    stderr: str
    returncode: int


Launcher = Callable[[StagingRoot, WorkerInvocation], WorkerResult]
Validator = Callable[[Path], None]
Publisher = Callable[[Path, Path], None]


def create_staging_root(destination: Path) -> StagingRoot:
    destination.parent.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix=f".{destination.name}.staging-", dir=destination.parent))
    try:
        root.chmod(0o700)
    except OSError as error:
        shutil.rmtree(root)
        raise PublicationFailedError(f"unable to secure staging root: {error}") from None
    return StagingRoot(root)


def _output_text(value: str | bytes | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode(errors="replace")
    return value


def launch_worker(staging: StagingRoot, worker: WorkerInvocation) -> WorkerResult:
    command = tuple(
        str(staging.root) if argument == STAGING_ROOT_PLACEHOLDER else argument
        for argument in worker.command
    )
    try:
        completed = subprocess.run(
            command,
            cwd=staging.root,
            capture_output=True,
            check=False,
            text=True,
            timeout=worker.timeout_seconds,
        )
    except subprocess.TimeoutExpired as error:
        raise WorkerTimedOutError(
            worker.timeout_seconds,
            _output_text(error.stdout),
            _output_text(error.stderr),
        ) from None
    return WorkerResult(completed.stdout, completed.stderr, completed.returncode)


def publish_no_replace(staged: Path, destination: Path) -> None:
    if destination.exists():
        raise DestinationCollisionError(destination)
    if os.name == "nt":
        try:
            os.rename(staged, destination)
        except FileExistsError:
            raise DestinationCollisionError(destination) from None
        return
    libc = ctypes.CDLL(None, use_errno=True)
    renameat2 = getattr(libc, "renameat2", None)
    if renameat2 is None:
        raise PublicationFailedError("renameat2(RENAME_NOREPLACE) is unavailable")
    result = renameat2(_AT_FDCWD, os.fsencode(staged), _AT_FDCWD, os.fsencode(destination), _RENAME_NOREPLACE)
    if result == 0:
        return
    error_number = ctypes.get_errno()
    if error_number == errno.EEXIST:
        raise DestinationCollisionError(destination) from None
    raise PublicationFailedError(os.strerror(error_number))


@dataclass(frozen=True, slots=True)
class PublicationRequest:
    destination: Path
    worker: WorkerInvocation
    validator: Validator
    launcher: Launcher = launch_worker
    publisher: Publisher | None = None


@dataclass(frozen=True, slots=True)
class PublicationResult:
    destination: Path
    stdout: str
    stderr: str


def run_publication_lifecycle(request: PublicationRequest) -> PublicationResult:
    staging = create_staging_root(request.destination)
    try:
        worker_result = request.launcher(staging, request.worker)
        if worker_result.returncode != 0:
            raise WorkerExitedError(worker_result.returncode, worker_result.stdout, worker_result.stderr)
        if not staging.package.is_dir():
            raise PackageMissingError(staging.package)
        request.validator(staging.package)
        (request.publisher or publish_no_replace)(staging.package, request.destination)
        return PublicationResult(request.destination, worker_result.stdout, worker_result.stderr)
    finally:
        if staging.root.exists():
            shutil.rmtree(staging.root)

