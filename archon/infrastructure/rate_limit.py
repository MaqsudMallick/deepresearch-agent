"""Rate limiting with token bucket algorithm."""

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any

from .observability import get_logger, metrics

logger = get_logger("rate_limit")


@dataclass
class TokenBucket:
    """
    Token bucket rate limiter.

    Allows 'burst' requests immediately, then refills at 'rate' tokens per second.
    """

    rate: float  # Tokens per second
    burst: int  # Maximum tokens (bucket capacity)
    tokens: float = field(init=False)
    last_update: float = field(init=False)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False)

    def __post_init__(self) -> None:
        self.tokens = float(self.burst)
        self.last_update = time.monotonic()

    def _refill(self) -> None:
        """Refill tokens based on elapsed time."""
        now = time.monotonic()
        elapsed = now - self.last_update
        self.tokens = min(self.burst, self.tokens + elapsed * self.rate)
        self.last_update = now

    async def acquire(self, tokens: int = 1) -> float:
        """
        Acquire tokens, waiting if necessary.

        Returns the time spent waiting (0 if no wait was needed).
        """
        async with self._lock:
            self._refill()

            if self.tokens >= tokens:
                self.tokens -= tokens
                return 0.0

            # Calculate wait time
            tokens_needed = tokens - self.tokens
            wait_time = tokens_needed / self.rate

            return wait_time

    async def acquire_or_wait(self, tokens: int = 1) -> float:
        """Acquire tokens, waiting if necessary. Returns wait time."""
        wait_time = await self.acquire(tokens)

        if wait_time > 0:
            await asyncio.sleep(wait_time)

        # After waiting, acquire the tokens
        async with self._lock:
            self._refill()
            self.tokens -= tokens

        return wait_time

    def try_acquire(self, tokens: int = 1) -> bool:
        """Try to acquire tokens without waiting. Returns True if successful."""
        self._refill()

        if self.tokens >= tokens:
            self.tokens -= tokens
            return True
        return False


class RateLimiter:
    """
    Multi-endpoint rate limiter.

    Manages separate rate limits for different endpoints/APIs.
    """

    def __init__(
        self,
        default_rate: float = 10.0,
        default_burst: int = 20,
    ) -> None:
        self.default_rate = default_rate
        self.default_burst = default_burst
        self._buckets: dict[str, TokenBucket] = {}
        self._lock = asyncio.Lock()

    def configure(
        self,
        endpoint: str,
        rate: float,
        burst: int | None = None,
    ) -> None:
        """Configure rate limit for a specific endpoint."""
        self._buckets[endpoint] = TokenBucket(
            rate=rate,
            burst=burst or int(rate * 2),
        )
        logger.debug(
            "rate_limit_configured",
            endpoint=endpoint,
            rate=rate,
            burst=burst or int(rate * 2),
        )

    def _get_bucket(self, endpoint: str) -> TokenBucket:
        """Get or create a bucket for an endpoint."""
        if endpoint not in self._buckets:
            self._buckets[endpoint] = TokenBucket(
                rate=self.default_rate,
                burst=self.default_burst,
            )
        return self._buckets[endpoint]

    async def acquire(self, endpoint: str, tokens: int = 1) -> float:
        """
        Acquire tokens for an endpoint, waiting if necessary.

        Returns the time spent waiting.
        """
        bucket = self._get_bucket(endpoint)
        wait_time = await bucket.acquire_or_wait(tokens)

        if wait_time > 0:
            logger.debug(
                "rate_limit_wait",
                endpoint=endpoint,
                wait_seconds=round(wait_time, 3),
            )
            metrics.rate_limit_hits_total.labels(endpoint=endpoint).inc()
            metrics.rate_limit_wait_seconds.labels(endpoint=endpoint).observe(wait_time)

        return wait_time

    def try_acquire(self, endpoint: str, tokens: int = 1) -> bool:
        """Try to acquire without waiting."""
        bucket = self._get_bucket(endpoint)
        return bucket.try_acquire(tokens)

    async def wait_for_capacity(self, endpoint: str, tokens: int = 1) -> None:
        """Wait until capacity is available."""
        await self.acquire(endpoint, tokens)

    def get_wait_time(self, endpoint: str, tokens: int = 1) -> float:
        """Get estimated wait time without acquiring."""
        bucket = self._get_bucket(endpoint)
        bucket._refill()

        if bucket.tokens >= tokens:
            return 0.0

        tokens_needed = tokens - bucket.tokens
        return tokens_needed / bucket.rate


# Pre-configured rate limits for common APIs
class RateLimitPresets:
    """Pre-configured rate limits for common external APIs."""

    # Search APIs
    SERPAPI = ("serpapi", 1.0, 5)  # 1 req/sec, burst of 5
    BRAVE_SEARCH = ("brave_search", 1.0, 5)
    GOOGLE_SEARCH = ("google_search", 0.5, 3)  # Conservative

    # Academic APIs
    ARXIV = ("arxiv", 0.33, 3)  # 1 req per 3 seconds
    SEMANTIC_SCHOLAR = ("semantic_scholar", 1.0, 5)
    CROSSREF = ("crossref", 10.0, 20)  # More generous

    # Web fetching
    WEB_FETCH = ("web_fetch", 5.0, 20)  # 5 req/sec for general fetching

    # LLM APIs
    ANTHROPIC = ("anthropic", 1.0, 5)
    OPENAI = ("openai", 3.0, 10)

    @classmethod
    def all_presets(cls) -> list[tuple[str, float, int]]:
        """Get all preset configurations."""
        return [
            cls.SERPAPI,
            cls.BRAVE_SEARCH,
            cls.GOOGLE_SEARCH,
            cls.ARXIV,
            cls.SEMANTIC_SCHOLAR,
            cls.CROSSREF,
            cls.WEB_FETCH,
            cls.ANTHROPIC,
            cls.OPENAI,
        ]


def create_default_rate_limiter() -> RateLimiter:
    """Create a rate limiter with all preset configurations."""
    limiter = RateLimiter()

    for endpoint, rate, burst in RateLimitPresets.all_presets():
        limiter.configure(endpoint, rate, burst)

    return limiter


# Global rate limiter instance
_global_rate_limiter: RateLimiter | None = None


def get_rate_limiter() -> RateLimiter:
    """Get the global rate limiter instance."""
    global _global_rate_limiter
    if _global_rate_limiter is None:
        _global_rate_limiter = create_default_rate_limiter()
    return _global_rate_limiter


class RateLimitedClient:
    """
    Mixin or wrapper for rate-limited HTTP clients.

    Usage:
        class MyAPIClient(RateLimitedClient):
            def __init__(self):
                super().__init__("my_api", rate=2.0, burst=10)

            async def fetch(self, url: str) -> Response:
                await self.wait_for_rate_limit()
                return await self._http_client.get(url)
    """

    def __init__(
        self,
        endpoint: str,
        rate: float | None = None,
        burst: int | None = None,
        limiter: RateLimiter | None = None,
    ) -> None:
        self._endpoint = endpoint
        self._limiter = limiter or get_rate_limiter()

        if rate is not None:
            self._limiter.configure(endpoint, rate, burst)

    async def wait_for_rate_limit(self, tokens: int = 1) -> float:
        """Wait for rate limit capacity."""
        return await self._limiter.acquire(self._endpoint, tokens)

    def check_rate_limit(self, tokens: int = 1) -> bool:
        """Check if rate limit allows request without waiting."""
        return self._limiter.try_acquire(self._endpoint, tokens)
