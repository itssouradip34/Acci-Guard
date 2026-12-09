"""Reliable Redis & in-memory job queue for async worker analysis with ack, visibility timeout, retries, job-size caps, and DLQ.

Security & reliability invariants:
- Raw media bytes are encrypted with AES-256-GCM before queue placement.
- Serialized jobs exceeding max_job_bytes are rejected before enqueue.
- Consumers move jobs from READY -> IN-FLIGHT with a visibility deadline and must ack() on success.
- Expired un-acked in-flight leases are reclaimed and re-queued (or DLQ'd once max_retries is reached).
- Redis backend enforces maxmemory-policy=noeviction so queued jobs/locks are never evicted under pressure.
"""

import base64
import json
import logging
import os
import time
from abc import ABC, abstractmethod
from collections import deque
from datetime import datetime, timezone
from typing import Any, Deque, Dict, List, Optional

from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from pydantic import BaseModel, Field

from services.common.config import AppSettings, decode_key_bytes, get_settings
from services.worker.sanitizer import MediaKind

logger = logging.getLogger("krsip.worker.queue")


class JobTooLargeError(ValueError):
    """Raised when a serialized QueuedAnalysisJob exceeds the configured byte limit."""


class QueuedAnalysisJob(BaseModel):
    job_id: str
    pass_id: str
    site_id: str
    sensor_id: str
    media_kind: MediaKind
    canonical_mime: str
    safe_extension: str
    sha256: str
    size_bytes: int
    captured_at: datetime
    is_synthetic: bool = False
    idempotency_key: str
    encrypted_metadata_b64: str
    metadata_nonce_b64: str
    encrypted_payload_b64: str
    payload_nonce_b64: str
    payload_key_id: str
    attempt: int = 0
    max_retries: int = 2
    last_error: Optional[str] = None
    enqueued_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


def encrypt_job_payload(
    job_id: str,
    raw_bytes: bytes,
    metadata: Optional[Dict[str, Any]] = None,
    settings: Optional[AppSettings] = None,
) -> tuple[str, str, str, str, str]:
    cfg = settings or get_settings()
    aes_key = decode_key_bytes(cfg.plate_encryption_key, min_bytes=32)[:32]
    kid = cfg.plate_encryption_key_id
    aesgcm = AESGCM(aes_key)

    p_nonce = os.urandom(12)
    p_ct = aesgcm.encrypt(p_nonce, raw_bytes, f"worker_job:{job_id}:{kid}".encode("utf-8"))

    m_nonce = os.urandom(12)
    m_bytes = json.dumps(metadata or {}, sort_keys=True, default=str).encode("utf-8")
    m_ct = aesgcm.encrypt(m_nonce, m_bytes, f"worker_meta:{job_id}:{kid}".encode("utf-8"))

    return (
        base64.b64encode(p_ct).decode("ascii"),
        base64.b64encode(p_nonce).decode("ascii"),
        base64.b64encode(m_ct).decode("ascii"),
        base64.b64encode(m_nonce).decode("ascii"),
        kid,
    )


def decrypt_job_payload(
    job: QueuedAnalysisJob,
    settings: Optional[AppSettings] = None,
) -> tuple[bytes, Dict[str, Any]]:
    cfg = settings or get_settings()
    if job.payload_key_id != cfg.plate_encryption_key_id:
        raise ValueError(f"Unknown payload encryption key_id '{job.payload_key_id}'.")
    aes_key = decode_key_bytes(cfg.plate_encryption_key, min_bytes=32)[:32]
    aesgcm = AESGCM(aes_key)

    p_nonce = base64.b64decode(job.payload_nonce_b64.encode("ascii"))
    p_ct = base64.b64decode(job.encrypted_payload_b64.encode("ascii"))
    raw_bytes = aesgcm.decrypt(p_nonce, p_ct, f"worker_job:{job.job_id}:{job.payload_key_id}".encode("utf-8"))

    m_nonce = base64.b64decode(job.metadata_nonce_b64.encode("ascii"))
    m_ct = base64.b64decode(job.encrypted_metadata_b64.encode("ascii"))
    meta_json = aesgcm.decrypt(m_nonce, m_ct, f"worker_meta:{job.job_id}:{job.payload_key_id}".encode("utf-8"))
    return raw_bytes, json.loads(meta_json.decode("utf-8"))


class AnalysisQueue(ABC):
    @abstractmethod
    def enqueue(self, job: QueuedAnalysisJob) -> None:
        """Validate serialized job size, push to ready queue, and record queued status."""

    @abstractmethod
    def promote_due_retries(self, now_ts: Optional[float] = None) -> int:
        """Move retry-scheduled jobs whose backoff elapsed back onto the ready queue."""

    @abstractmethod
    def reclaim_expired_inflight(self, now_ts: Optional[float] = None) -> int:
        """Reclaim un-acked jobs past visibility_timeout (re-queue or DLQ)."""

    @abstractmethod
    def dequeue(self, *, timeout_seconds: int = 0) -> Optional[QueuedAnalysisJob]:
        """Atomically move next ready job to in-flight state with visibility deadline."""

    @abstractmethod
    def ack(self, job_id: str) -> bool:
        """Acknowledge successful completion and remove job from in-flight tracking."""

    @abstractmethod
    def schedule_retry(self, job: QueuedAnalysisJob, *, delay_seconds: float, error: str) -> None:
        """Clear in-flight lease, increment attempt, and schedule delayed retry."""

    @abstractmethod
    def send_to_dlq(self, job: QueuedAnalysisJob, *, error: str) -> None:
        """Clear in-flight lease and move permanently failing job to dead-letter queue."""

    @abstractmethod
    def set_job_status(self, job_id: str, status_payload: Dict[str, Any]) -> None:
        """Store queryable status snapshot for job_id."""

    @abstractmethod
    def get_job_status(self, job_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve status snapshot for job_id."""

    @abstractmethod
    def list_dlq(self, limit: int = 50) -> List[QueuedAnalysisJob]:
        """Inspect dead-lettered jobs."""

    @abstractmethod
    def queue_size(self) -> int:
        """Number of ready jobs waiting in queue."""

    @abstractmethod
    def inflight_size(self) -> int:
        """Number of un-acked in-flight jobs."""

    @abstractmethod
    def dlq_size(self) -> int:
        """Number of dead-lettered jobs."""

    @abstractmethod
    def health_check(self) -> bool:
        """Return True if queue backend is reachable."""


class MemoryAnalysisQueue(AnalysisQueue):
    """In-memory reliable queue with ack, visibility timeout, retry ZSET simulation, and DLQ."""

    def __init__(
        self,
        *,
        visibility_timeout_seconds: float = 30.0,
        max_job_bytes: int = 15 * 1024 * 1024,
    ) -> None:
        self.visibility_timeout_seconds = max(0.01, float(visibility_timeout_seconds))
        self.max_job_bytes = max(1024, int(max_job_bytes))
        self._ready: Deque[str] = deque()
        self._inflight: Dict[str, tuple[float, str]] = {}
        self._retry: List[tuple[float, str]] = []
        self._dlq: List[str] = []
        self._statuses: Dict[str, Dict[str, Any]] = {}

    def _serialize_bounded(self, job: QueuedAnalysisJob) -> str:
        raw = job.model_dump_json()
        raw_len = len(raw.encode("utf-8"))
        if raw_len > self.max_job_bytes:
            raise JobTooLargeError(
                f"Serialized analysis job size ({raw_len} bytes) exceeds cap ({self.max_job_bytes} bytes)."
            )
        return raw

    def enqueue(self, job: QueuedAnalysisJob) -> None:
        raw = self._serialize_bounded(job)
        self._ready.append(raw)
        self.set_job_status(
            job.job_id,
            {
                "job_id": job.job_id,
                "pass_id": job.pass_id,
                "site_id": job.site_id,
                "status": "queued",
                "attempt": job.attempt,
            },
        )

    def promote_due_retries(self, now_ts: Optional[float] = None) -> int:
        now = now_ts if now_ts is not None else time.time()
        due = [raw for ts, raw in self._retry if ts <= now]
        self._retry = [(ts, raw) for ts, raw in self._retry if ts > now]
        for raw in due:
            self._ready.append(raw)
        return len(due)

    def reclaim_expired_inflight(self, now_ts: Optional[float] = None) -> int:
        now = now_ts if now_ts is not None else time.time()
        expired_ids = [jid for jid, (deadline, _raw) in self._inflight.items() if deadline <= now]
        reclaimed = 0
        for jid in expired_ids:
            _, raw = self._inflight.pop(jid)
            job = QueuedAnalysisJob.model_validate_json(raw)
            err = "visibility_timeout_expired"
            if job.attempt < job.max_retries:
                updated = job.model_copy(update={"attempt": job.attempt + 1, "last_error": err})
                self._ready.append(updated.model_dump_json())
                self.set_job_status(
                    job.job_id,
                    {
                        "job_id": job.job_id,
                        "pass_id": job.pass_id,
                        "site_id": job.site_id,
                        "status": "requeued_timeout",
                        "attempt": updated.attempt,
                        "last_error": err,
                    },
                )
            else:
                self.send_to_dlq(job, error=err)
            reclaimed += 1
        return reclaimed

    def dequeue(self, *, timeout_seconds: int = 0) -> Optional[QueuedAnalysisJob]:
        self.reclaim_expired_inflight()
        self.promote_due_retries()
        if not self._ready:
            return None
        raw = self._ready.popleft()
        job = QueuedAnalysisJob.model_validate_json(raw)
        self._inflight[job.job_id] = (time.time() + self.visibility_timeout_seconds, raw)
        return job

    def ack(self, job_id: str) -> bool:
        return self._inflight.pop(job_id, None) is not None

    def schedule_retry(self, job: QueuedAnalysisJob, *, delay_seconds: float, error: str) -> None:
        self._inflight.pop(job.job_id, None)
        updated = job.model_copy(
            update={"attempt": job.attempt + 1, "last_error": error[:500]}
        )
        self._retry.append((time.time() + max(0.0, delay_seconds), updated.model_dump_json()))
        self.set_job_status(
            job.job_id,
            {
                "job_id": job.job_id,
                "pass_id": job.pass_id,
                "site_id": job.site_id,
                "status": "retry_scheduled",
                "attempt": updated.attempt,
                "last_error": updated.last_error,
            },
        )

    def send_to_dlq(self, job: QueuedAnalysisJob, *, error: str) -> None:
        self._inflight.pop(job.job_id, None)
        failed = job.model_copy(update={"last_error": error[:500]})
        self._dlq.append(failed.model_dump_json())
        self.set_job_status(
            job.job_id,
            {
                "job_id": job.job_id,
                "pass_id": job.pass_id,
                "site_id": job.site_id,
                "status": "dead_lettered",
                "attempt": job.attempt,
                "last_error": failed.last_error,
            },
        )

    def set_job_status(self, job_id: str, status_payload: Dict[str, Any]) -> None:
        self._statuses[job_id] = dict(status_payload)

    def get_job_status(self, job_id: str) -> Optional[Dict[str, Any]]:
        val = self._statuses.get(job_id)
        return dict(val) if val is not None else None

    def list_dlq(self, limit: int = 50) -> List[QueuedAnalysisJob]:
        return [QueuedAnalysisJob.model_validate_json(x) for x in self._dlq[:limit]]

    def queue_size(self) -> int:
        return len(self._ready)

    def inflight_size(self) -> int:
        return len(self._inflight)

    def dlq_size(self) -> int:
        return len(self._dlq)

    def health_check(self) -> bool:
        return True


class RedisAnalysisQueue(AnalysisQueue):
    """Reliable Redis-backed queue with LMOVE in-flight lease, visibility ZSET, ack, retries, and DLQ."""

    READY_LIST = "krsip:queue:analysis"
    PROCESSING_LIST = "krsip:queue:analysis:processing"
    INFLIGHT_HASH = "krsip:queue:analysis:inflight"
    VISIBILITY_ZSET = "krsip:queue:analysis:visibility"
    RETRY_ZSET = "krsip:queue:analysis:retry"
    DLQ_LIST = "krsip:queue:analysis:dlq"
    STATUS_PREFIX = "krsip:queue:analysis:status:"

    def __init__(
        self,
        redis_url: str,
        *,
        status_ttl_seconds: int = 86400,
        visibility_timeout_seconds: float = 30.0,
        max_job_bytes: int = 15 * 1024 * 1024,
        enforce_noeviction: bool = True,
    ) -> None:
        import redis

        self.client = redis.Redis.from_url(redis_url, decode_responses=True)
        self.status_ttl_seconds = status_ttl_seconds
        self.visibility_timeout_seconds = max(0.01, float(visibility_timeout_seconds))
        self.max_job_bytes = max(1024, int(max_job_bytes))
        self.enforce_noeviction = enforce_noeviction
        if self.enforce_noeviction:
            try:
                self.ensure_noeviction()
            except Exception as exc:
                logger.warning("Could not verify/set Redis noeviction on init: %s", exc)

    def ensure_noeviction(self) -> str:
        cfg = self.client.config_get("maxmemory-policy")
        policy = str(cfg.get("maxmemory-policy", "")).lower()
        if policy != "noeviction":
            self.client.config_set("maxmemory-policy", "noeviction")
            cfg = self.client.config_get("maxmemory-policy")
            policy = str(cfg.get("maxmemory-policy", "")).lower()
        if policy != "noeviction":
            raise RuntimeError(f"Redis maxmemory-policy must be 'noeviction', got '{policy}'.")
        return policy

    def _serialize_bounded(self, job: QueuedAnalysisJob) -> str:
        raw = job.model_dump_json()
        raw_len = len(raw.encode("utf-8"))
        if raw_len > self.max_job_bytes:
            raise JobTooLargeError(
                f"Serialized analysis job size ({raw_len} bytes) exceeds cap ({self.max_job_bytes} bytes)."
            )
        return raw

    def _clear_inflight(self, job_id: str) -> bool:
        raw = self.client.hget(self.INFLIGHT_HASH, job_id)
        pipe = self.client.pipeline()
        pipe.hdel(self.INFLIGHT_HASH, job_id)
        pipe.zrem(self.VISIBILITY_ZSET, job_id)
        if raw is not None:
            pipe.lrem(self.PROCESSING_LIST, 1, raw)
        res = pipe.execute()
        return bool(res[0] or res[1])

    def enqueue(self, job: QueuedAnalysisJob) -> None:
        raw = self._serialize_bounded(job)
        self.client.rpush(self.READY_LIST, raw)
        self.set_job_status(
            job.job_id,
            {
                "job_id": job.job_id,
                "pass_id": job.pass_id,
                "site_id": job.site_id,
                "status": "queued",
                "attempt": job.attempt,
            },
        )

    def promote_due_retries(self, now_ts: Optional[float] = None) -> int:
        now = now_ts if now_ts is not None else time.time()
        due = self.client.zrangebyscore(self.RETRY_ZSET, "-inf", now)
        promoted = 0
        for raw in due:
            if self.client.zrem(self.RETRY_ZSET, raw):
                self.client.rpush(self.READY_LIST, raw)
                promoted += 1
        return promoted

    def reclaim_expired_inflight(self, now_ts: Optional[float] = None) -> int:
        now = now_ts if now_ts is not None else time.time()
        expired_ids = self.client.zrangebyscore(self.VISIBILITY_ZSET, "-inf", now)
        reclaimed = 0
        for job_id in expired_ids:
            if not self.client.zrem(self.VISIBILITY_ZSET, job_id):
                continue
            raw = self.client.hget(self.INFLIGHT_HASH, job_id)
            self.client.hdel(self.INFLIGHT_HASH, job_id)
            if not raw:
                continue
            self.client.lrem(self.PROCESSING_LIST, 1, raw)
            job = QueuedAnalysisJob.model_validate_json(raw)
            err = "visibility_timeout_expired"
            if job.attempt < job.max_retries:
                updated = job.model_copy(update={"attempt": job.attempt + 1, "last_error": err})
                self.client.rpush(self.READY_LIST, updated.model_dump_json())
                self.set_job_status(
                    job.job_id,
                    {
                        "job_id": job.job_id,
                        "pass_id": job.pass_id,
                        "site_id": job.site_id,
                        "status": "requeued_timeout",
                        "attempt": updated.attempt,
                        "last_error": err,
                    },
                )
            else:
                self.send_to_dlq(job, error=err)
            reclaimed += 1
        return reclaimed

    def dequeue(self, *, timeout_seconds: int = 0) -> Optional[QueuedAnalysisJob]:
        self.reclaim_expired_inflight()
        self.promote_due_retries()
        if timeout_seconds > 0:
            raw = self.client.blmove(
                self.READY_LIST, self.PROCESSING_LIST, timeout_seconds, "LEFT", "RIGHT"
            )
        else:
            raw = self.client.lmove(self.READY_LIST, self.PROCESSING_LIST, "LEFT", "RIGHT")
        if raw is None:
            return None
        job = QueuedAnalysisJob.model_validate_json(raw)
        deadline = time.time() + self.visibility_timeout_seconds
        pipe = self.client.pipeline()
        pipe.hset(self.INFLIGHT_HASH, job.job_id, raw)
        pipe.zadd(self.VISIBILITY_ZSET, {job.job_id: deadline})
        pipe.execute()
        return job

    def ack(self, job_id: str) -> bool:
        return self._clear_inflight(job_id)

    def schedule_retry(self, job: QueuedAnalysisJob, *, delay_seconds: float, error: str) -> None:
        self._clear_inflight(job.job_id)
        updated = job.model_copy(
            update={"attempt": job.attempt + 1, "last_error": error[:500]}
        )
        run_at = time.time() + max(0.0, delay_seconds)
        self.client.zadd(self.RETRY_ZSET, {updated.model_dump_json(): run_at})
        self.set_job_status(
            job.job_id,
            {
                "job_id": job.job_id,
                "pass_id": job.pass_id,
                "site_id": job.site_id,
                "status": "retry_scheduled",
                "attempt": updated.attempt,
                "last_error": updated.last_error,
            },
        )

    def send_to_dlq(self, job: QueuedAnalysisJob, *, error: str) -> None:
        self._clear_inflight(job.job_id)
        failed = job.model_copy(update={"last_error": error[:500]})
        self.client.rpush(self.DLQ_LIST, failed.model_dump_json())
        self.set_job_status(
            job.job_id,
            {
                "job_id": job.job_id,
                "pass_id": job.pass_id,
                "site_id": job.site_id,
                "status": "dead_lettered",
                "attempt": job.attempt,
                "last_error": failed.last_error,
            },
        )

    def set_job_status(self, job_id: str, status_payload: Dict[str, Any]) -> None:
        self.client.setex(
            f"{self.STATUS_PREFIX}{job_id}",
            self.status_ttl_seconds,
            json.dumps(status_payload, default=str),
        )

    def get_job_status(self, job_id: str) -> Optional[Dict[str, Any]]:
        raw = self.client.get(f"{self.STATUS_PREFIX}{job_id}")
        return json.loads(raw) if raw else None

    def list_dlq(self, limit: int = 50) -> List[QueuedAnalysisJob]:
        raws = self.client.lrange(self.DLQ_LIST, 0, max(0, limit - 1))
        return [QueuedAnalysisJob.model_validate_json(x) for x in raws]

    def queue_size(self) -> int:
        return int(self.client.llen(self.READY_LIST))

    def inflight_size(self) -> int:
        return int(self.client.hlen(self.INFLIGHT_HASH))

    def dlq_size(self) -> int:
        return int(self.client.llen(self.DLQ_LIST))

    def health_check(self) -> bool:
        try:
            return bool(self.client.ping())
        except Exception:
            return False


def create_analysis_queue(settings: Optional[AppSettings] = None) -> AnalysisQueue:
    cfg = settings or get_settings()
    if cfg.pass_staging.lower() == "redis":
        return RedisAnalysisQueue(
            cfg.redis_url,
            visibility_timeout_seconds=cfg.queue_visibility_timeout_seconds,
            max_job_bytes=cfg.queue_max_job_bytes,
            enforce_noeviction=cfg.queue_enforce_redis_noeviction,
        )
    return MemoryAnalysisQueue(
        visibility_timeout_seconds=cfg.queue_visibility_timeout_seconds,
        max_job_bytes=cfg.queue_max_job_bytes,
    )
