"""Bounded answering-request retries; never retries tools or ASR uploads."""

import time

from filemem.errors import FileMemError
from filemem.harness.contracts import ModelRetry


def wait_for_retry(delay, check):
    end = time.monotonic() + delay
    while True:
        check()
        remaining = end - time.monotonic()
        if remaining <= 0:
            return
        time.sleep(min(0.1, remaining))


def retry_stream(attempt, check, can_retry):
    """Initial attempt plus three retries; outer application owns budgets.

    Retry notices require consumers to discard all previously yielded draft text.
    Each attempt closes before waiting. No new prompts or fallback destination.
    """
    for index in range(4):
        check()
        try:
            stream = attempt()
            try:
                yield from stream
            finally:
                stream.close()
            return
        except FileMemError as exc:
            if exc.code != "provider_error" or not exc.retryable or index == 3:
                raise
            check()
            delay = 2 ** index
            if not can_retry(delay):
                raise
            yield ModelRetry(index + 1, delay, reason=str(exc))
            wait_for_retry(delay, check)
            yield ModelRetry(index + 1, 0, phase="requesting")
