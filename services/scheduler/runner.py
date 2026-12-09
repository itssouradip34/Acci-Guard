"""Dedicated scheduler process guarded by Redis distributed locks.

Ensures only ONE scheduler instance executes flush_expired_passes and purge_expired_evidence
across horizontally scaled deployments.
"""

import logging
import signal
import time
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Optional

from sqlalchemy.orm import Session

from services.common.config import get_settings
from services.common.locks import DistributedLock, create_distributed_lock
from services.common.retention import purge_expired_evidence
from services.common.staging import PassStagingBuffer, create_staging_buffer
from services.common.storage import ObjectStorage, create_object_storage

logger = logging.getLogger("krsip.scheduler")

LOCK_FLUSH_STAGED = "lock:krsip:scheduler:flush_staged"
LOCK_PURGE_EXPIRED = "lock:krsip:scheduler:purge_expired"


class MaintenanceScheduler:
    """Runs timeout finalization and retention purge under per-job distributed locks."""

    def __init__(
        self,
        *,
        lock: DistributedLock,
        session_factory: Callable[[], Session],
        staging_buffer: PassStagingBuffer,
        object_storage: ObjectStorage,
        flush_fn: Callable[..., list[Dict[str, Any]]],
        lock_ttl_ms: int = 25000,
    ) -> None:
        self.lock = lock
        self.session_factory = session_factory
        self.staging_buffer = staging_buffer
        self.object_storage = object_storage
        self.flush_fn = flush_fn
        self.lock_ttl_ms = lock_ttl_ms

    def run_flush_expired_job(self, *, now: Optional[datetime] = None) -> Dict[str, Any]:
        with self.lock.hold(LOCK_FLUSH_STAGED, ttl_ms=self.lock_ttl_ms) as acquired:
            if not acquired:
                return {"job": "flush_expired_passes", "acquired": False, "flushed_count": 0}
            cutoff = now or datetime.now(timezone.utc)
            with self.session_factory() as db:
                flushed = self.flush_fn(db, self.staging_buffer, now_ts=cutoff.timestamp())
            return {
                "job": "flush_expired_passes",
                "acquired": True,
                "flushed_count": len(flushed),
                "passes": flushed,
            }

    def run_purge_expired_job(self, *, now: Optional[datetime] = None) -> Dict[str, Any]:
        with self.lock.hold(LOCK_PURGE_EXPIRED, ttl_ms=self.lock_ttl_ms) as acquired:
            if not acquired:
                return {"job": "purge_expired_evidence", "acquired": False, "purged_count": 0}
            cutoff = now or datetime.now(timezone.utc)
            with self.session_factory() as db:
                result = purge_expired_evidence(db, self.object_storage, now=cutoff)
            return {"job": "purge_expired_evidence", "acquired": True, **result}

    def run_once(self, *, now: Optional[datetime] = None) -> Dict[str, Any]:
        return {
            "flush": self.run_flush_expired_job(now=now),
            "purge": self.run_purge_expired_job(now=now),
        }


def main() -> None:
    """CLI entrypoint (`python -m services.scheduler.runner`)."""
    from services.api.main import SessionLocal, flush_expired_passes

    settings = get_settings()
    scheduler = MaintenanceScheduler(
        lock=create_distributed_lock(settings),
        session_factory=SessionLocal,
        staging_buffer=create_staging_buffer(settings),
        object_storage=create_object_storage(settings),
        flush_fn=flush_expired_passes,
    )

    running = True

    def _stop(_signum, _frame) -> None:
        nonlocal running
        running = False

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)

    interval = max(5, int(settings.maintenance_interval_seconds))
    while running:
        try:
            scheduler.run_once()
        except Exception:
            logger.exception("Scheduled maintenance cycle failed.")
        time.sleep(interval)


if __name__ == "__main__":
    main()
