"""Retry with back-off that keeps waiting time out of the measured request latency."""

from __future__ import annotations

import random
import time
from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class CallStats:
    """How a call went: ``latency_s`` is the successful attempt only."""

    latency_s: float
    retries: int
    wait_s: float


def retry_after_seconds(exc: BaseException) -> float | None:
    """The ``retry-after`` header of an HTTP error response, in seconds, if present."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    value = headers.get("retry-after")
    try:
        return float(value) if value is not None else None
    except ValueError:  # an HTTP date instead of seconds
        return None


def call_with_retries[T](
    fn: Callable[[], T],
    retry_on: tuple[type[BaseException], ...],
    max_retries: int = 5,
    base_delay: float = 1.0,
    max_delay: float = 60.0,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.perf_counter,
) -> tuple[T, CallStats]:
    """Call ``fn``, retrying exceptions in ``retry_on`` up to ``max_retries`` times.

    The delay is the server's ``retry-after`` when given, else exponential
    back-off with jitter (``base_delay * 2**attempt``), capped at ``max_delay``.
    The last exception is re-raised once retries are exhausted, and at once
    when the server asks for a wait longer than ``max_delay``: that means a
    quota such as requests per day is exhausted, and short retries cannot help.
    """
    if max_retries < 0:
        raise ValueError("max_retries must be >= 0")
    waited = 0.0
    for attempt in range(max_retries + 1):
        start = clock()
        try:
            result = fn()
        except retry_on as exc:
            delay = retry_after_seconds(exc)
            if attempt == max_retries or (delay is not None and delay > max_delay):
                raise
            if delay is None:
                delay = min(base_delay * 2**attempt * (0.5 + random.random() / 2), max_delay)
            delay = max(delay, 0.0)
            sleep(delay)
            waited += delay
            continue
        return result, CallStats(latency_s=clock() - start, retries=attempt, wait_s=waited)
    raise AssertionError("unreachable")  # pragma: no cover
