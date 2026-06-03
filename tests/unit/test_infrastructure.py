"""Tests for infrastructure components."""

import asyncio
import pytest

from archon.infrastructure.errors import (
    ArchonError,
    ToolError,
    RateLimitError,
    RetryableToolError,
)
from archon.infrastructure.config import Settings, get_settings
from archon.infrastructure.rate_limit import TokenBucket, RateLimiter
from archon.infrastructure.retry import RetryHandler, RetryConfig


class TestErrors:
    """Test error hierarchy."""

    def test_archon_error_basic(self):
        error = ArchonError("Test error")
        assert str(error) == "Test error"
        assert error.context == {}

    def test_archon_error_with_context(self):
        error = ArchonError("Test error", {"key": "value"})
        assert "key=value" in str(error)
        assert error.context == {"key": "value"}

    def test_tool_error(self):
        error = ToolError("Tool failed", tool_name="web.search")
        assert error.tool_name == "web.search"
        assert "tool=web.search" in str(error)

    def test_rate_limit_error(self):
        error = RateLimitError("api", retry_after=30.0)
        assert error.endpoint == "api"
        assert error.retry_after == 30.0
        assert isinstance(error, RetryableToolError)

    def test_error_inheritance(self):
        error = RateLimitError("api")
        assert isinstance(error, ToolError)
        assert isinstance(error, ArchonError)
        assert isinstance(error, Exception)


class TestConfig:
    """Test configuration management."""

    def test_default_settings(self):
        settings = Settings()
        assert settings.llm_temperature == 0.0
        assert settings.max_iterations == 50
        assert settings.max_retries == 3

    def test_get_settings_cached(self):
        s1 = get_settings()
        s2 = get_settings()
        assert s1 is s2  # Same instance (cached)


class TestRateLimiting:
    """Test rate limiting components."""

    @pytest.mark.asyncio
    async def test_token_bucket_immediate(self):
        bucket = TokenBucket(rate=10.0, burst=10)
        wait = await bucket.acquire(1)
        assert wait == 0.0

    @pytest.mark.asyncio
    async def test_token_bucket_exhaustion(self):
        bucket = TokenBucket(rate=1.0, burst=2)
        # Exhaust bucket
        await bucket.acquire(2)
        # Next acquire should need to wait
        wait = await bucket.acquire(1)
        assert wait > 0

    def test_token_bucket_try_acquire(self):
        bucket = TokenBucket(rate=10.0, burst=5)
        assert bucket.try_acquire(3) is True
        assert bucket.try_acquire(3) is False  # Not enough tokens

    @pytest.mark.asyncio
    async def test_rate_limiter_configure(self):
        limiter = RateLimiter()
        limiter.configure("test_api", rate=100.0, burst=50)
        wait = await limiter.acquire("test_api", 10)
        assert wait == 0.0  # Should be immediate with high limits

    @pytest.mark.asyncio
    async def test_rate_limiter_default_bucket(self):
        limiter = RateLimiter(default_rate=100.0, default_burst=100)
        wait = await limiter.acquire("unknown_api", 1)
        assert wait == 0.0


class TestRetry:
    """Test retry functionality."""

    @pytest.mark.asyncio
    async def test_retry_success_first_try(self):
        handler = RetryHandler(RetryConfig(max_attempts=3))

        async def success():
            return "ok"

        result = await handler.execute(success)
        assert result == "ok"

    @pytest.mark.asyncio
    async def test_retry_eventual_success(self):
        handler = RetryHandler(RetryConfig(max_attempts=3, min_wait=0.01))
        attempts = 0

        async def fail_then_succeed():
            nonlocal attempts
            attempts += 1
            if attempts < 2:
                raise RetryableToolError("Temporary failure")
            return "ok"

        result = await handler.execute(fail_then_succeed)
        assert result == "ok"
        assert attempts == 2

    @pytest.mark.asyncio
    async def test_retry_exhaustion(self):
        handler = RetryHandler(RetryConfig(max_attempts=2, min_wait=0.01))

        async def always_fail():
            raise RetryableToolError("Always fails")

        with pytest.raises(RetryableToolError):
            await handler.execute(always_fail)

    @pytest.mark.asyncio
    async def test_retry_non_retryable(self):
        handler = RetryHandler(RetryConfig(max_attempts=3))

        async def non_retryable_error():
            raise ValueError("Not retryable")

        with pytest.raises(ValueError):
            await handler.execute(non_retryable_error)
