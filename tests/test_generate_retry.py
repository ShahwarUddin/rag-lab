from types import SimpleNamespace
from typing import Any

import pytest

from rag_lab.generate import OpenAICompatibleGenerator
from rag_lab.generate.retry import call_with_retries, retry_after_seconds
from rag_lab.models import Chunk


class _TransientError(Exception):
    def __init__(self, retry_after: str | None = None) -> None:
        super().__init__("try again")
        headers = {} if retry_after is None else {"retry-after": retry_after}
        self.response = SimpleNamespace(headers=headers)


class _FatalError(Exception):
    pass


class _Clock:
    """Fake clock: every call to fn takes 2 s, every sleep advances time too."""

    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def _flaky(clock: _Clock, failures: list[BaseException], value: str = "ok") -> Any:
    def fn() -> str:
        clock.now += 2.0
        if failures:
            raise failures.pop(0)
        return value

    return fn


def test_retry_after_header_is_used_and_kept_out_of_latency() -> None:
    clock = _Clock()
    fn = _flaky(clock, [_TransientError("3"), _TransientError("0.5")])
    result, stats = call_with_retries(
        fn, (_TransientError,), max_retries=5, sleep=clock.sleep, clock=clock
    )
    assert result == "ok"
    assert clock.sleeps == [3.0, 0.5]
    assert stats.retries == 2
    assert stats.wait_s == 3.5
    assert stats.latency_s == 2.0


def test_backoff_without_header_is_exponential_and_capped() -> None:
    clock = _Clock()
    fn = _flaky(clock, [_TransientError() for _ in range(5)])
    call_with_retries(
        fn,
        (_TransientError,),
        max_retries=5,
        base_delay=1.0,
        max_delay=10.0,
        sleep=clock.sleep,
        clock=clock,
    )
    first, second, third, fourth, capped = clock.sleeps
    assert 0.5 <= first <= 1.0
    assert 1.0 <= second <= 2.0
    assert 2.0 <= third <= 4.0
    assert 4.0 <= fourth <= 8.0
    assert 8.0 <= capped <= 10.0


def test_exhausted_quota_is_not_retried() -> None:
    # e.g. a requests-per-day limit: the server asks to come back in 14 minutes
    clock = _Clock()
    fn = _flaky(clock, [_TransientError("1"), _TransientError("864")])
    with pytest.raises(_TransientError):
        call_with_retries(
            fn, (_TransientError,), max_retries=5, max_delay=60.0, sleep=clock.sleep, clock=clock
        )
    assert clock.sleeps == [1.0]


def test_gives_up_after_max_retries_and_does_not_retry_other_errors() -> None:
    clock = _Clock()
    with pytest.raises(_TransientError):
        call_with_retries(
            _flaky(clock, [_TransientError("0")] * 3),
            (_TransientError,),
            max_retries=2,
            sleep=clock.sleep,
            clock=clock,
        )
    assert len(clock.sleeps) == 2
    with pytest.raises(_FatalError):
        call_with_retries(
            _flaky(clock, [_FatalError()]), (_TransientError,), sleep=clock.sleep, clock=clock
        )
    with pytest.raises(ValueError):
        call_with_retries(lambda: 1, (_TransientError,), max_retries=-1)


def test_retry_after_parsing() -> None:
    assert retry_after_seconds(_TransientError("2.5")) == 2.5
    assert retry_after_seconds(_TransientError("Wed, 16 Dec 2026 07:00:00 GMT")) is None
    assert retry_after_seconds(_TransientError()) is None
    assert retry_after_seconds(ValueError()) is None


def test_generator_reports_retries() -> None:
    calls: list[int] = []

    def create(**kwargs: Any) -> SimpleNamespace:
        calls.append(1)
        if len(calls) == 1:
            raise _TransientError("1")
        message = SimpleNamespace(content="Yes [1].")
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason="stop")], usage=None
        )

    sleeps: list[float] = []
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    gen = OpenAICompatibleGenerator(
        "m", client=client, retry_on=(_TransientError,), sleep=sleeps.append
    )
    out = gen.generate("q?", [Chunk(id="a", doc_id="a", text="t", position=0)])
    assert out.cited_ids == ["a"]
    assert (out.retries, out.retry_wait_s) == (1, 1.0)
    assert sleeps == [1.0]
    assert out.prompt_tokens is None
