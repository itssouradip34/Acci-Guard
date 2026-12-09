"""Distributed lock abstraction for single-instance scheduled maintenance jobs."""

import threading
import time
import uuid
from abc import ABC, abstractmethod
from contextlib import contextmanager
from typing import Dict, Iterator, Optional

from services.common.config import AppSettings, get_settings

_LUA_RELEASE_SCRIPT = """
if redis.call("get", KEYS[1]) == ARGV[1] then
    return redis.call("del", KEYS[1])
else
    return 0
end
"""


class DistributedLock(ABC):
    @abstractmethod
    def acquire(self, name: str, *, ttl_ms: int = 30000) -> Optional[str]:
        """Attempt non-blocking acquisition; return fence token if acquired else None."""

    @abstractmethod
    def release(self, name: str, token: str) -> bool:
        """Release lock only if held by token."""

    @contextmanager
    def hold(self, name: str, *, ttl_ms: int = 30000) -> Iterator[bool]:
        token = self.acquire(name, ttl_ms=ttl_ms)
        if token is None:
            yield False
            return
        try:
            yield True
        finally:
            self.release(name, token)


class MemoryDistributedLock(DistributedLock):
    """Thread-safe in-memory distributed lock test double with TTL expiry."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._held: Dict[str, tuple[str, float]] = {}

    def acquire(self, name: str, *, ttl_ms: int = 30000) -> Optional[str]:
        now = time.monotonic()
        with self._lock:
            existing = self._held.get(name)
            if existing is not None and existing[1] > now:
                return None
            token = uuid.uuid4().hex
            self._held[name] = (token, now + (ttl_ms / 1000.0))
            return token

    def release(self, name: str, token: str) -> bool:
        with self._lock:
            existing = self._held.get(name)
            if existing is not None and existing[0] == token:
                self._held.pop(name, None)
                return True
            return False


class RedisDistributedLock(DistributedLock):
    """Atomic Redis SET NX PX + Lua compare-and-delete distributed lock."""

    def __init__(self, redis_url: str) -> None:
        import redis

        self.client = redis.Redis.from_url(redis_url, decode_responses=True)
        self._release_script = self.client.register_script(_LUA_RELEASE_SCRIPT)

    def acquire(self, name: str, *, ttl_ms: int = 30000) -> Optional[str]:
        token = uuid.uuid4().hex
        acquired = self.client.set(name, token, nx=True, px=max(1000, int(ttl_ms)))
        return token if acquired else None

    def release(self, name: str, token: str) -> bool:
        res = self._release_script(keys=[name], args=[token])
        return bool(res)


def create_distributed_lock(settings: Optional[AppSettings] = None) -> DistributedLock:
    cfg = settings or get_settings()
    if cfg.pass_staging.lower() == "redis":
        return RedisDistributedLock(cfg.redis_url)
    return MemoryDistributedLock()
