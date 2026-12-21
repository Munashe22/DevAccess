"""Per-turn deadline and optional wall-clock measurements."""

import math
import threading
import time
from _thread import LockType, RLock
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

_DEADLINE: ContextVar[float | None] = ContextVar("turn_deadline", default=None)
_TIMINGS: ContextVar[dict[str, float] | None] = ContextVar("turn_timings", default=None)


class TurnTimeout(TimeoutError):
    """The turn has used its time budget."""


@contextmanager
def turn_deadline(
    seconds: float | None,
) -> Iterator[None]:
    """Limit new work in the turn and respect any enclosing deadline."""
    if seconds is None:
        yield
        return
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("turn timeout must be finite and positive")
    end = time.monotonic() + seconds
    parent = _DEADLINE.get()
    token = _DEADLINE.set(end if parent is None else min(end, parent))
    try:
        yield
    finally:
        _DEADLINE.reset(token)


def remaining_timeout(
    limit: float,
) -> float:
    """Return the shorter of an operation's timeout and the time left."""
    end = _DEADLINE.get()
    if end is None:
        return limit
    remaining = end - time.monotonic()
    if remaining <= 0:
        raise TurnTimeout("turn deadline reached")
    return min(limit, remaining)


@contextmanager
def track_timings() -> Iterator[dict[str, float]]:
    """Collect stage timings for the current turn."""
    timings: dict[str, float] = {}
    token = _TIMINGS.set(timings)
    try:
        yield timings
    finally:
        _TIMINGS.reset(token)


@contextmanager
def measure(
    name: str,
) -> Iterator[None]:
    """Add wall time to a named metric when timing is active."""
    timings = _TIMINGS.get()
    if timings is None:
        yield
        return
    started = time.perf_counter()
    try:
        yield
    finally:
        timings[name] = timings.get(name, 0.0) + (time.perf_counter() - started)


@contextmanager
def turn_lock(
    lock: LockType | RLock,
    metric: str,
) -> Iterator[None]:
    """Measure and bound waiting for a shared resource."""
    with measure(metric):
        if not lock.acquire(timeout=remaining_timeout(threading.TIMEOUT_MAX)):
            raise TurnTimeout("turn deadline reached waiting for a shared resource")
    try:
        remaining_timeout(math.inf)
        yield
    finally:
        lock.release()
