"""Subprocess isolation for native solver calls (defense-in-depth, task 15).

A native solver (SCIP's nonlinear API) can abort the whole process (``SIGABRT``)
on pathological input. That is a C-level abort Python cannot catch with
``try``/``except``. To keep a single bad model from killing the entire test
suite or campaign, the risky solve is run in a child process. If the child dies
without producing a result, the parent raises :class:`NativeSolverCrash` — a
typed, catchable error — instead of dying itself.

This is defense-in-depth: well-formed models solve fine inline, and the
containment only costs one process spawn when isolation is requested.
"""

from __future__ import annotations

import multiprocessing as mp
from collections.abc import Callable
from typing import Any

__all__ = ["NativeSolverCrash", "run_isolated"]


class NativeSolverCrash(RuntimeError):
    """A native solver crashed (aborted) inside an isolated child process.

    Raised instead of letting the child's native abort kill the parent, so the
    caller can record a typed failure and continue.
    """


def _child(
    func: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any], conn: Any
) -> None:
    """Run ``func(*args, **kwargs)`` and send ``("ok", result)`` or an error tag."""
    try:
        result = func(*args, **kwargs)
    except BaseException as exc:  # noqa: BLE001 - forward ANY Python error to the parent
        try:
            conn.send(("error", exc))
        except Exception:  # noqa: BLE001 - exc itself may be unpicklable
            try:
                conn.send(("error_repr", f"{type(exc).__name__}: {exc}"))
            except Exception:  # noqa: BLE001, S110 - last-resort: nothing sendable
                pass
        finally:
            conn.close()
        return
    try:
        conn.send(("ok", result))
    finally:
        conn.close()


def run_isolated(
    func: Callable[..., Any], *args: Any, timeout_s: float = 120.0, **kwargs: Any
) -> Any:
    """Run ``func(*args, **kwargs)`` in a child process and contain native crashes.

    Args:
        func: A picklable (module-level) callable to run in the child.
        *args: Positional arguments forwarded to ``func`` (must be picklable).
        timeout_s: Watchdog; the child is terminated after this many seconds.
        **kwargs: Keyword arguments forwarded to ``func`` (must be picklable).

    Returns:
        The child's return value on success.

    Raises:
        NativeSolverCrash: the child died without a result (native abort /
            segfault) or exceeded ``timeout_s``.
        Any exception the child raised in Python is re-raised in the caller.
    """
    ctx = mp.get_context("spawn")
    parent_conn, child_conn = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=_child, args=(func, args, kwargs, child_conn))
    proc.start()
    child_conn.close()
    proc.join(timeout=timeout_s)
    if proc.is_alive():
        proc.terminate()
        proc.join(timeout=5)
        if proc.is_alive():
            proc.kill()
            proc.join()
        raise NativeSolverCrash(f"isolated solve timed out after {timeout_s}s")
    crash_message = f"isolated solve crashed in child process (exit code {proc.exitcode})"
    try:
        has_result = parent_conn.poll(timeout=1.0)
    except (BrokenPipeError, EOFError, OSError):
        # The child died abruptly (a native abort breaks the pipe).
        raise NativeSolverCrash(crash_message) from None
    if has_result:
        try:
            tag, payload = parent_conn.recv()
        except (BrokenPipeError, EOFError, OSError):
            raise NativeSolverCrash(crash_message) from None
        if tag == "ok":
            return payload
        if tag == "error":
            raise payload
        raise RuntimeError(str(payload))
    raise NativeSolverCrash(crash_message)
