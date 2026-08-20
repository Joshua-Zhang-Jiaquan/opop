from __future__ import annotations

import os
import subprocess
import threading
from dataclasses import dataclass
from enum import StrEnum, unique
from typing import BinaryIO, Final

_READ_SIZE: Final = 64 * 1024


@unique
class ProcessStatus(StrEnum):
    COMPLETED = "completed"
    OUTPUT_LIMIT = "output_limit"
    TIMEOUT = "timeout"


@dataclass(frozen=True, slots=True)
class ResourcePolicy:
    timeout_seconds: float
    max_output_bytes: int
    max_memory_bytes: int = 4 * 1024 * 1024 * 1024
    max_file_bytes: int = 64 * 1024 * 1024
    max_processes: int = 32
    max_descriptors: int = 64

    def __post_init__(self) -> None:
        if self.timeout_seconds <= 0:
            raise ResourcePolicyError("timeout_seconds must be positive")
        if min(
            self.max_output_bytes,
            self.max_memory_bytes,
            self.max_file_bytes,
            self.max_processes,
            self.max_descriptors,
        ) <= 0:
            raise ResourcePolicyError("resource limits must be positive")

    @classmethod
    def default(cls) -> ResourcePolicy:
        return cls(timeout_seconds=30.0, max_output_bytes=1024 * 1024)


@dataclass(frozen=True, slots=True)
class ResourcePolicyError(Exception):
    detail: str

    def __str__(self) -> str:
        return f"invalid sandbox resource policy: {self.detail}"


@dataclass(frozen=True, slots=True)
class ProcessCapture:
    status: ProcessStatus
    returncode: int | None
    stdout: bytes
    stderr: bytes


class _OutputBudget:
    def __init__(self, limit: int) -> None:
        self._limit = limit
        self._used = 0
        self._lock = threading.Lock()

    def take(self, chunk: bytes) -> tuple[bytes, bool]:
        with self._lock:
            remaining = max(0, self._limit - self._used)
            accepted = chunk[:remaining]
            self._used += len(accepted)
            return accepted, len(chunk) > remaining


def _kill_process_group(process: subprocess.Popen[bytes]) -> None:
    try:
        os.kill(-process.pid, 9)
    except ProcessLookupError:
        return


def _collect_stream(
    stream: BinaryIO,
    budget: _OutputBudget,
    chunks: list[bytes],
    exceeded: threading.Event,
    process: subprocess.Popen[bytes],
) -> None:
    while chunk := stream.read(_READ_SIZE):
        accepted, over_limit = budget.take(chunk)
        chunks.append(accepted)
        if over_limit:
            exceeded.set()
            _kill_process_group(process)
            return


def invoke_bubblewrap(argv: tuple[str, ...], policy: ResourcePolicy) -> ProcessCapture:
    process = subprocess.Popen(
        argv,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        close_fds=True,
        env={},
        shell=False,
        start_new_session=True,
    )
    assert process.stdout is not None
    assert process.stderr is not None
    budget = _OutputBudget(policy.max_output_bytes)
    exceeded = threading.Event()
    stdout_chunks: list[bytes] = []
    stderr_chunks: list[bytes] = []
    readers = (
        threading.Thread(
            target=_collect_stream,
            args=(process.stdout, budget, stdout_chunks, exceeded, process),
        ),
        threading.Thread(
            target=_collect_stream,
            args=(process.stderr, budget, stderr_chunks, exceeded, process),
        ),
    )
    for reader in readers:
        reader.start()
    timed_out = False
    try:
        returncode = process.wait(timeout=policy.timeout_seconds)
    except subprocess.TimeoutExpired:
        timed_out = True
        _kill_process_group(process)
        returncode = process.wait()
    for reader in readers:
        reader.join()
    process.stdout.close()
    process.stderr.close()
    if timed_out:
        status = ProcessStatus.TIMEOUT
    elif exceeded.is_set():
        status = ProcessStatus.OUTPUT_LIMIT
    else:
        status = ProcessStatus.COMPLETED
    return ProcessCapture(status, returncode, b"".join(stdout_chunks), b"".join(stderr_chunks))
