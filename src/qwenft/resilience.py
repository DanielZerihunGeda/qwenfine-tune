"""Retry policy and CUDA memory recovery for Runs."""

import errno
import logging
import time
from collections.abc import Callable
from typing import ParamSpec, TypeVar
from urllib.error import URLError

from opentelemetry import trace
from tenacity import (
    RetryCallState,
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)

from qwenft.config import RetryConfig


class RetryableError(Exception):
    """A transient failure that may succeed after waiting."""


class FatalError(Exception):
    """A failure that must stop the operation."""


class OOMError(Exception):
    """CUDA memory pressure requiring a smaller batch."""


_TRANSIENT = {
    errno.EAGAIN,
    errno.EINTR,
    errno.ENETDOWN,
    errno.ENETUNREACH,
    errno.EHOSTUNREACH,
    errno.ETIMEDOUT,
}


def classify(exc: BaseException) -> type[RetryableError | FatalError | OOMError]:
    """Return the recovery category, defaulting unknown errors to fatal."""
    if isinstance(exc, FatalError):
        return FatalError
    if isinstance(exc, RetryableError):
        return RetryableError
    # torch.cuda.OutOfMemoryError can be an alias of torch.OutOfMemoryError.
    cls = type(exc)
    if (
        isinstance(exc, OOMError)
        or (cls.__name__ == "OutOfMemoryError" and cls.__module__ in {"torch", "torch.cuda"})
        or "cuda out of memory" in str(exc).lower()
    ):
        return OOMError
    # urllib exposes status directly, requests/httpx attach a response.
    response = getattr(exc, "response", exc)
    status = getattr(response, "status_code", getattr(response, "status", None))
    if isinstance(status, int):
        return RetryableError if status == 429 or 500 <= status < 600 else FatalError
    if isinstance(exc, URLError) and isinstance(exc.reason, OSError):
        return classify(exc.reason)
    if isinstance(exc, ConnectionError | TimeoutError):
        return RetryableError
    if isinstance(exc, OSError) and exc.errno in _TRANSIENT:
        return RetryableError
    return FatalError


P = ParamSpec("P")
T = TypeVar("T")


def _record_attempt(state: RetryCallState) -> None:
    operation = getattr(state.fn, "__qualname__", "operation")
    logging.getLogger(__name__).info("%s attempt %d", operation, state.attempt_number)
    trace.get_current_span().add_event(
        "backoff.attempt", {"operation": operation, "attempt": state.attempt_number}
    )


def with_backoff(
    *,
    attempts: int = 6,
    base: float = 2,
    cap: float = 300,
    sleep: Callable[[float], None] = time.sleep,
) -> Callable[[Callable[P, T]], Callable[P, T]]:
    """Decorate a synchronous operation. Delays are in seconds."""
    return retry(
        before=_record_attempt,
        sleep=sleep,
        retry=retry_if_exception(lambda exc: classify(exc) is RetryableError),
        stop=stop_after_attempt(attempts),
        wait=wait_exponential_jitter(multiplier=base, max=cap),
        reraise=True,
    )


def with_retry_policy(policy: RetryConfig) -> Callable[[Callable[P, T]], Callable[P, T]]:
    """with_backoff with the attempts and delays of a Run's retry config."""
    return with_backoff(attempts=policy.attempts, base=policy.base_seconds, cap=policy.cap_seconds)


def oom_fallback(
    fn: Callable[[int, int], T], batch: int, grad_accum: int, *, allow_fallback: bool = True
) -> T:
    """Call fn(batch, grad_accum), and after CUDA OOM retry once with half the batch.

    The retry raises gradient accumulation so that every row of the effective batch is
    still used: double for an even batch. Out of memory is fatal on the retry, at a
    single-row batch that cannot be halved, or when allow_fallback is False.
    """
    try:
        return fn(batch, grad_accum)
    except Exception as exc:
        if classify(exc) is not OOMError:
            raise
        if not allow_fallback:
            raise FatalError("CUDA out of memory after the fallback was used") from exc
        if batch == 1:
            raise FatalError("CUDA out of memory with a single-row batch") from exc

    # Leave the exception handler first so its traceback can release tensors.
    smaller = batch // 2
    try:
        return fn(smaller, -(-batch * grad_accum // smaller))
    except Exception as exc:
        if classify(exc) is OOMError:
            raise FatalError("CUDA out of memory after retry") from exc
        raise
