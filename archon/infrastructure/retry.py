"""Retry logic with exponential backoff and jitter."""

import asyncio
import random
from dataclasses import dataclass
from functools import wraps
from typing import Any, Callable, TypeVar, ParamSpec

from tenacity import (
    AsyncRetrying,
    RetryError,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

from .errors import RetryableToolError, RateLimitError, NetworkError
from .observability import get_logger, metrics

logger = get_logger("retry")

P = ParamSpec("P")
T = TypeVar("T")


@dataclass
class RetryConfig:
    """Configuration for retry behavior."""

    max_attempts: int = 3
    min_wait: float = 1.0
    max_wait: float = 60.0
    jitter: float = 1.0
    retryable_exceptions: tuple[type[Exception], ...] = (
        RetryableToolError,
        RateLimitError,
        NetworkError,
    )


DEFAULT_RETRY_CONFIG = RetryConfig()


def with_retry(
    config: RetryConfig | None = None,
    operation_name: str | None = None,
) -> Callable[[Callable[P, T]], Callable[P, T]]:
    """
    Decorator for adding retry logic with exponential backoff.

    Usage:
        @with_retry(RetryConfig(max_attempts=5))
        async def fetch_data(url: str) -> dict:
            ...
    """
    cfg = config or DEFAULT_RETRY_CONFIG

    def decorator(func: Callable[P, T]) -> Callable[P, T]:
        op_name = operation_name or func.__name__

        @wraps(func)
        async def wrapper(*args: P.args, **kwargs: P.kwargs) -> T:
            attempt = 0

            async for attempt_obj in AsyncRetrying(
                stop=stop_after_attempt(cfg.max_attempts),
                wait=wait_exponential_jitter(
                    initial=cfg.min_wait,
                    max=cfg.max_wait,
                    jitter=cfg.jitter,
                ),
                retry=retry_if_exception_type(cfg.retryable_exceptions),
                reraise=True,
            ):
                with attempt_obj:
                    attempt += 1
                    if attempt > 1:
                        logger.warning(
                            "retry_attempt",
                            operation=op_name,
                            attempt=attempt,
                            max_attempts=cfg.max_attempts,
                        )
                        metrics.retries_total.labels(
                            operation=op_name,
                            attempt=str(attempt),
                        ).inc()

                    return await func(*args, **kwargs)

            # Should not reach here, but satisfy type checker
            raise RuntimeError("Retry loop exited unexpectedly")

        return wrapper  # type: ignore

    return decorator


class RetryHandler:
    """
    Class-based retry handler for more control over retry behavior.

    Usage:
        handler = RetryHandler(config)
        result = await handler.execute(async_func, arg1, arg2, kwarg=value)
    """

    def __init__(self, config: RetryConfig | None = None) -> None:
        self.config = config or DEFAULT_RETRY_CONFIG
        self.logger = get_logger("retry_handler")

    async def execute(
        self,
        func: Callable[..., Any],
        *args: Any,
        operation_name: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Execute a function with retry logic."""
        op_name = operation_name or getattr(func, "__name__", "unknown")
        attempt = 0
        last_exception: Exception | None = None

        while attempt < self.config.max_attempts:
            attempt += 1
            try:
                if asyncio.iscoroutinefunction(func):
                    return await func(*args, **kwargs)
                else:
                    return func(*args, **kwargs)

            except self.config.retryable_exceptions as e:
                last_exception = e

                if attempt >= self.config.max_attempts:
                    self.logger.error(
                        "retry_exhausted",
                        operation=op_name,
                        attempts=attempt,
                        error=str(e),
                    )
                    raise

                wait_time = self._calculate_wait_time(attempt, e)

                self.logger.warning(
                    "retry_scheduled",
                    operation=op_name,
                    attempt=attempt,
                    max_attempts=self.config.max_attempts,
                    wait_seconds=round(wait_time, 2),
                    error=str(e),
                )

                metrics.retries_total.labels(
                    operation=op_name,
                    attempt=str(attempt),
                ).inc()

                await asyncio.sleep(wait_time)

            except Exception:
                # Non-retryable exception
                raise

        if last_exception:
            raise last_exception
        raise RuntimeError("Retry loop completed without result or exception")

    def _calculate_wait_time(self, attempt: int, exception: Exception) -> float:
        """Calculate wait time with exponential backoff and jitter."""
        # Check if exception specifies retry_after
        if isinstance(exception, RateLimitError) and exception.retry_after:
            return exception.retry_after

        # Exponential backoff: min_wait * 2^(attempt-1)
        base_wait = self.config.min_wait * (2 ** (attempt - 1))

        # Cap at max_wait
        capped_wait = min(base_wait, self.config.max_wait)

        # Add jitter: random value between 0 and jitter
        jitter = random.uniform(0, self.config.jitter)

        return capped_wait + jitter


async def retry_with_backoff(
    func: Callable[..., Any],
    *args: Any,
    max_attempts: int = 3,
    min_wait: float = 1.0,
    max_wait: float = 60.0,
    retryable_exceptions: tuple[type[Exception], ...] = (RetryableToolError,),
    **kwargs: Any,
) -> Any:
    """
    Simple function-based retry with backoff.

    For when you don't want to use the decorator pattern.
    """
    handler = RetryHandler(
        RetryConfig(
            max_attempts=max_attempts,
            min_wait=min_wait,
            max_wait=max_wait,
            retryable_exceptions=retryable_exceptions,
        )
    )
    return await handler.execute(func, *args, **kwargs)
