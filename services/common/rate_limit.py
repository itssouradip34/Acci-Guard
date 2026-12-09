"""Per-site upload rate limiting (Redis-backed & in-memory fixed-window limiter)."""

import math
import threading
import time
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, Optional

from services.common.config import AppSettings, get_settings


@dataclass(frozen=True)
class RateLimitResult:
    allowed: bool
    remaining: int
    retry_after_seconds: int


class SiteRateLimiter(ABC):
    @abstractmethod
    def check_and_consume(self, site_id: str, *, limit: int, window_seconds: int) -> RateLimitResult:
        """Record an upload attempt for site_id and return allow/deny decision."""


class MemorySiteRateLimiter(SiteRateLimiter):
    """Thread-safe sliding-window rate limiter per site_id."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._buckets: Dict[str, Deque[float]] = {}

    def check_and_consume(self, site_id: str, *, limit: int, window_seconds: int) -> RateLimitResult:
        now = time.monotonic()
        cutoff = now - float(window_seconds)
        with self._lock:
            q = self._buckets.setdefault(site_id, deque())
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= limit:
                retry_after = max(1, int(math.ceil(q[0] + window_seconds - now)))
                return RateLimitResult(allowed=False, remaining=0, retry_after_seconds=retry_after)
            q.append(now)
            return RateLimitResult(allowed=True, remaining=max(0, limit - len(q)), retry_after_seconds=0)


class RedisSiteRateLimiter(SiteRateLimiter):
    """Atomic Redis fixed-window per-site rate limiter."""

    def __init__(self, redis_url: str) -> None:
        import redis

        self.client = redis.Redis.from_url(redis_url, decode_responses=True)

    def check_and_consume(self, site_id: str, *, limit: int, window_seconds: int) -> RateLimitResult:
        bucket = int(time.time() // max(1, window_seconds))
        key = f"krsip:ratelimit:upload:{site_id}:{bucket}"
        count = int(self.client.incr(key))
        if count == 1:
            self.client.expire(key, max(1, window_seconds + 2))
        if count > limit:
            ttl = self.client.ttl(key)
            retry_after = max(1, int(ttl if isinstance(ttl, int) and ttl > 0 else window_seconds))
            return RateLimitResult(allowed=False, remaining=0, retry_after_seconds=retry_after)
        return RateLimitResult(allowed=True, remaining=max(0, limit - count), retry_after_seconds=0)


def create_rate_limiter(settings: Optional[AppSettings] = None) -> SiteRateLimiter:
    cfg = settings or get_settings()
    if cfg.pass_staging.lower() == "redis":
        return RedisSiteRateLimiter(cfg.redis_url)
    return MemorySiteRateLimiter()
