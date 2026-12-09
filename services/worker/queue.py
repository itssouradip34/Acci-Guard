"""Redis & in-memory job queue for async worker analysis with retries and DLQ.

Raw media bytes are encrypted with AES-256-GCM before queue placement so
plaintext images/video/audio never sit unencrypted in Redis.
"""

import base64
import json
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
        """Push a new job onto the ready queue and record initial queued status."""

    @abstractmethod
    def promote_due_retries(self, now_ts: Optional[float] = None) -> int:
        """Move retry-scheduled jobs whose backoff elapsed back onto the ready queue."""

    @abstractmethod
    def dequeue(self, *, timeout_seconds: int = 0) -> Optional[QueuedAnalysisJob]:
        """Pop the next ready job, or None if queue is empty."""

    @abstractmethod
    def schedule_retry(self, job: QueuedAnalysisJob, *, delay_seconds: float, error: str) -> None:
        """Increment attempt and schedule job for delayed retry."""

    @abstractmethod
    def send_to_dlq(self, job: QueuedAnalysisJob, *, error: str) -> None:
        """Move permanently failing job to dead-letter queue."""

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
    def dlq_size(self) -> int:
        """Number of dead-lettered jobs."""

    @abstractmethod
    def health_check(self) -> bool:
        """Return True if queue backend is reachable."""


class MemoryAnalysisQueue(AnalysisQueue):
    """In-memory queue double with delayed retry ZSET simulation and DLQ."""

    def __init__(self) -> None:
        self._ready: Deque[str] = deque()
        self._retry: List[tuple[float, str]] = []
        self._dlq: List[str] = []
        self._statuses: Dict[str, Dict[str, Any]] = {}

    def enqueue(self, job: QueuedAnalysisJob) -> None:
        self._ready.append(job.model_dump_json())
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

    def dequeue(self, *, timeout_seconds: int = 0) -> Optional[QueuedAnalysisJob]:
        self.promote_due_retries()
        if not self._ready:
            return None
        return QueuedAnalysisJob.model_validate_json(self._ready.popleft())

    def schedule_retry(self, job: QueuedAnalysisJob, *, delay_seconds: float, error: str) -> None:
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

    def dlq_size(self) -> int:
        return len(self._dlq)

    def health_check(self) -> bool:
        return True


class RedisAnalysisQueue(AnalysisQueue):
    """Redis-backed FIFO queue + retry ZSET + DLQ list."""

    READY_LIST = "krsip:queue:analysis"
    RETRY_ZSET = "krsip:queue:analysis:retry"
    DLQ_LIST = "krsip:queue:analysis:dlq"
    STATUS_PREFIX = "krsip:queue:analysis:status:"

    def __init__(self, redis_url: str, *, status_ttl_seconds: int = 86400) -> None:
        import redis

        self.client = redis.Redis.from_url(redis_url, decode_responses=True)
        self.status_ttl_seconds = status_ttl_seconds

    def enqueue(self, job: QueuedAnalysisJob) -> None:
        self.client.rpush(self.READY_LIST, job.model_dump_json())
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

    def dequeue(self, *, timeout_seconds: int = 0) -> Optional[QueuedAnalysisJob]:
        self.promote_due_retries()
        if timeout_seconds > 0:
            item = self.client.blpop(self.READY_LIST, timeout=timeout_seconds)
            if not item:
                return None
            return QueuedAnalysisJob.model_validate_json(item[1])
        raw = self.client.lpop(self.READY_LIST)
        if raw is None:
            return None
        return QueuedAnalysisJob.model_validate_json(raw)

    def schedule_retry(self, job: QueuedAnalysisJob, *, delay_seconds: float, error: str) -> None:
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
        return RedisAnalysisQueue(cfg.redis_url)
    return MemoryAnalysisQueue()
