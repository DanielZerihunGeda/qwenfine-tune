import errno
import logging
from types import SimpleNamespace
from urllib.error import HTTPError, URLError

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from qwenft.resilience import (
    FatalError,
    OOMError,
    RetryableError,
    classify,
    oom_fallback,
    with_backoff,
)

TorchOOM = type("OutOfMemoryError", (RuntimeError,), {"__module__": "torch.cuda"})


@pytest.mark.parametrize(
    ("error", "category"),
    [
        (ConnectionError(), RetryableError),
        (TimeoutError(), RetryableError),
        (OSError(errno.EAGAIN, "try again"), RetryableError),
        (OSError(errno.ENETUNREACH, "unreachable"), RetryableError),
        (HTTPError("https://example.org", 429, "slow down", {}, None), RetryableError),
        (HTTPError("https://example.org", 503, "unavailable", {}, None), RetryableError),
        (HTTPError("https://example.org", 401, "unauthorized", {}, None), FatalError),
        (FileNotFoundError(), FatalError),
        (PermissionError(), FatalError),
        (ValueError(), FatalError),
        (TypeError(), FatalError),
        (KeyError(), FatalError),
        (RuntimeError("unknown"), FatalError),
        (RuntimeError("CUDA out of memory. Tried to allocate 1 GiB"), OOMError),
        (TorchOOM(), OOMError),
        (OOMError(), OOMError),
        (RetryableError(), RetryableError),
        (FatalError("CUDA out of memory"), FatalError),
    ],
)
def test_error_category(error, category):
    assert classify(error) is category


@pytest.mark.parametrize(
    ("status", "category"), [(429, RetryableError), (502, RetryableError), (404, FatalError)]
)
def test_http_client_response_status(status, category):
    class ClientError(Exception):
        response = SimpleNamespace(status_code=status)

    assert classify(ClientError()) is category


def test_url_wrapped_timeout_is_retryable():
    assert classify(URLError(TimeoutError())) is RetryableError


def test_transient_failure_exhausts_six_attempts_with_exponential_jitter():
    sleeps = []
    attempts = 0

    @with_backoff(sleep=sleeps.append)
    def download():
        nonlocal attempts
        attempts += 1
        raise TimeoutError("unreachable")

    with pytest.raises(TimeoutError, match="unreachable"):
        download()
    assert attempts == 6
    for delay, base in zip(sleeps, (2, 4, 8, 16, 32), strict=True):
        assert base <= delay <= base + 1


@pytest.mark.parametrize("error", [ValueError(), OOMError(), FatalError()])
def test_non_retryable_errors_propagate_immediately(error):
    sleeps = []

    @with_backoff(sleep=sleeps.append)
    def train():
        raise error

    with pytest.raises(type(error)):
        train()
    assert sleeps == []


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ({"attempts": 11}, [300, 300]),
        ({"attempts": 4, "base": 4, "cap": 3}, [3, 3, 3]),
    ],
)
def test_backoff_caps_delays(options, expected):
    sleeps = []

    @with_backoff(sleep=sleeps.append, **options)
    def offline():
        raise ConnectionError

    with pytest.raises(ConnectionError):
        offline()
    assert len(sleeps) == options["attempts"] - 1
    assert sleeps[-len(expected) :] == expected


def test_every_attempt_logs_and_emits_a_span_event_without_arguments(caplog):
    provider = TracerProvider()
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    results = iter([None, "ok"])

    @with_backoff(sleep=lambda _: None)
    def download(token):
        result = next(results)
        if result is None:
            raise TimeoutError(token)
        return result

    caplog.set_level(logging.INFO)
    with provider.get_tracer("test").start_as_current_span("Run"):
        assert download("private") == "ok"
    provider.shutdown()
    (span,) = exporter.get_finished_spans()
    assert [event.attributes["attempt"] for event in span.events] == [1, 2]
    assert len(caplog.messages) == 2
    assert "private" not in caplog.text + span.to_json()


def test_oom_fallback_preserves_effective_batch_size():
    batches = []

    def train(batch, grad_accum):
        batches.append((batch, grad_accum))
        if batch > 1:
            raise RuntimeError("CUDA out of memory")
        return "done"

    assert oom_fallback(train, 2, 4) == "done"
    assert batches == [(2, 4), (1, 8)]


def test_second_oom_is_fatal():
    batches = []

    def train(size, grad_accum):
        batches.append((size, grad_accum))
        raise OOMError

    with pytest.raises(FatalError):
        oom_fallback(train, 4, 2)
    assert batches == [(4, 2), (2, 4)]


def test_oom_at_a_single_row_microbatch_is_fatal_without_a_retry():
    batches = []

    def train(size, grad_accum):
        batches.append((size, grad_accum))
        raise OOMError

    with pytest.raises(FatalError):
        oom_fallback(train, 1, 2)
    assert batches == [(1, 2)]


def test_oom_fallback_for_an_odd_batch_keeps_every_row():
    batches = []

    def train(size, grad_accum):
        batches.append((size, grad_accum))
        if size > 1:
            raise OOMError
        return "done"

    assert oom_fallback(train, 3, 4) == "done"
    assert batches == [(3, 4), (1, 12)]


def test_oom_without_a_fallback_left_is_fatal():
    def train(size, grad_accum):
        raise OOMError

    with pytest.raises(FatalError, match="out of memory"):
        oom_fallback(train, 4, 2, allow_fallback=False)
