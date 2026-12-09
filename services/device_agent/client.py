"""Resilient encrypted edge device-agent client with size caps, retention, and dead-letter queue.

Guarantees:
- Local SQLite WAL queue encrypts all payload JSON and binary blobs at rest with AES-256-GCM;
  no plaintext plates or raw media bytes are stored on disk.
- Strict FIFO flush ordering (`seq ASC`): 408/429/5xx/network outage stops the flush immediately
  so newer events never overtake earlier unsent events.
- Permanently rejected 4xx events (`400 <= code < 500`, excluding 408/429) are moved into an
  encrypted `dead_letter_events` table with status & reason so valid subsequent items continue.
- Enforces configurable disk byte/event count caps (`SpoolCapacityError`) and TTL retention pruning.
"""

import json
import os
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Protocol

import httpx
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from services.common.config import decode_key_bytes, get_settings
from services.common.schemas import ModuleSignal
from services.worker.sanitizer import MediaKind


class SpoolCapacityError(RuntimeError):
    """Raised when the encrypted local spool reaches its configured byte or event cap."""


@dataclass(frozen=True)
class DeadLetterItem:
    seq: int
    kind: str
    idempotency_key: str
    site_id: str
    sensor_id: str
    http_status: int
    error_detail: str
    rejected_at: str
    expires_at: str
    payload: Dict[str, Any]


@dataclass(frozen=True)
class FlushReport:
    attempted: int
    succeeded: int
    dead_lettered: int
    stopped_offline: bool
    remaining_queued: int
    uploaded_keys: List[str]


class AgentTransport(Protocol):
    def post_signal(self, *, headers: Dict[str, str], payload: Dict[str, Any]) -> tuple[int, Dict[str, Any]]: ...

    def post_upload(
        self,
        *,
        headers: Dict[str, str],
        data: Dict[str, str],
        content: bytes,
        content_type: str,
    ) -> tuple[int, Dict[str, Any]]: ...


class HttpxAgentTransport:
    """Default HTTPX transport for edge device agents."""

    def __init__(self, base_url: str, timeout_seconds: float = 15.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

    def post_signal(self, *, headers: Dict[str, str], payload: Dict[str, Any]) -> tuple[int, Dict[str, Any]]:
        with httpx.Client(timeout=self.timeout_seconds) as client:
            resp = client.post(f"{self.base_url}/api/v1/signals", headers=headers, json=payload)
        return resp.status_code, _safe_json(resp)

    def post_upload(
        self,
        *,
        headers: Dict[str, str],
        data: Dict[str, str],
        content: bytes,
        content_type: str,
    ) -> tuple[int, Dict[str, Any]]:
        with httpx.Client(timeout=self.timeout_seconds) as client:
            resp = client.post(
                f"{self.base_url}/api/v1/ingest/upload",
                headers=headers,
                data=data,
                files={"file": ("artifact.bin", content, content_type)},
            )
        return resp.status_code, _safe_json(resp)


def _safe_json(resp: httpx.Response) -> Dict[str, Any]:
    try:
        val = resp.json()
        return val if isinstance(val, dict) else {"body": val}
    except Exception:
        return {"detail": resp.text}


def _is_permanent_4xx(status_code: int) -> bool:
    return 400 <= status_code < 500 and status_code not in (408, 429)


class LocalEventSpool:
    """Encrypted, bounded-size, TTL-retained SQLite WAL spool with dead-letter table."""

    def __init__(
        self,
        db_path: Path,
        *,
        encryption_key: Optional[str] = None,
        max_spool_bytes: int = 50 * 1024 * 1024,
        max_spool_events: int = 5000,
        retention_seconds: int = 7 * 86400,
        dead_letter_retention_seconds: int = 14 * 86400,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        raw_key = encryption_key or get_settings().device_spool_key or os.getenv("KRSIP_DEVICE_SPOOL_KEY", "")
        if not raw_key.strip():
            raise RuntimeError("Missing device spool encryption key (KRSIP_DEVICE_SPOOL_KEY).")
        self._aes_key = decode_key_bytes(raw_key, min_bytes=32)[:32]
        self.max_spool_bytes = max(1024, int(max_spool_bytes))
        self.max_spool_events = max(1, int(max_spool_events))
        self.retention_seconds = max(1, int(retention_seconds))
        self.dead_letter_retention_seconds = max(1, int(dead_letter_retention_seconds))
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS buffered_events (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    kind TEXT NOT NULL,
                    idempotency_key TEXT NOT NULL UNIQUE,
                    site_id TEXT NOT NULL,
                    sensor_id TEXT NOT NULL,
                    payload_nonce BLOB NOT NULL,
                    payload_ciphertext BLOB NOT NULL,
                    blob_nonce BLOB,
                    blob_ciphertext BLOB,
                    content_type TEXT,
                    stored_bytes INTEGER NOT NULL,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    last_error TEXT,
                    created_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS dead_letter_events (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    kind TEXT NOT NULL,
                    idempotency_key TEXT NOT NULL UNIQUE,
                    site_id TEXT NOT NULL,
                    sensor_id TEXT NOT NULL,
                    payload_nonce BLOB NOT NULL,
                    payload_ciphertext BLOB NOT NULL,
                    blob_nonce BLOB,
                    blob_ciphertext BLOB,
                    content_type TEXT,
                    stored_bytes INTEGER NOT NULL,
                    http_status INTEGER NOT NULL,
                    error_detail TEXT NOT NULL,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    rejected_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL
                );
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS ix_buffered_expires ON buffered_events (expires_at, seq);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS ix_dlq_expires ON dead_letter_events (expires_at, seq);"
            )

    def _encrypt_blob(self, plaintext: bytes, *, aad: bytes) -> tuple[bytes, bytes]:
        nonce = os.urandom(12)
        ct = AESGCM(self._aes_key).encrypt(nonce, plaintext, aad)
        return nonce, ct

    def _decrypt_blob(self, nonce: bytes, ciphertext: bytes, *, aad: bytes) -> bytes:
        return AESGCM(self._aes_key).decrypt(nonce, ciphertext, aad)

    def prune_expired(self, now: Optional[datetime] = None) -> int:
        cutoff_iso = (now or datetime.now(timezone.utc)).isoformat()
        with self._connect() as conn:
            c1 = conn.execute("DELETE FROM buffered_events WHERE expires_at <= ?", (cutoff_iso,)).rowcount
            c2 = conn.execute("DELETE FROM dead_letter_events WHERE expires_at <= ?", (cutoff_iso,)).rowcount
        return int(c1 or 0) + int(c2 or 0)

    def current_usage(self) -> tuple[int, int]:
        with self._connect() as conn:
            r1 = conn.execute(
                "SELECT COUNT(*) AS cnt, COALESCE(SUM(stored_bytes), 0) AS total FROM buffered_events"
            ).fetchone()
            r2 = conn.execute(
                "SELECT COUNT(*) AS cnt, COALESCE(SUM(stored_bytes), 0) AS total FROM dead_letter_events"
            ).fetchone()
        cnt = int(r1["cnt"]) + int(r2["cnt"])
        total = int(r1["total"]) + int(r2["total"])
        return cnt, total

    def enqueue(
        self,
        *,
        kind: Literal["signal", "upload"],
        site_id: str,
        sensor_id: str,
        payload: Dict[str, Any],
        idempotency_key: str,
        blob_bytes: Optional[bytes] = None,
        content_type: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> int:
        ts = now or datetime.now(timezone.utc)
        self.prune_expired(now=ts)

        aad_base = f"{site_id}:{idempotency_key}".encode("utf-8")
        p_nonce, p_ct = self._encrypt_blob(
            json.dumps(payload, default=str).encode("utf-8"),
            aad=b"payload:" + aad_base,
        )
        b_nonce: Optional[bytes] = None
        b_ct: Optional[bytes] = None
        stored_bytes = len(p_ct)
        if blob_bytes is not None:
            b_nonce, b_ct = self._encrypt_blob(blob_bytes, aad=b"blob:" + aad_base)
            stored_bytes += len(b_ct)

        cur_events, cur_bytes = self.current_usage()
        if cur_events + 1 > self.max_spool_events:
            raise SpoolCapacityError(
                f"Device spool event cap exceeded ({cur_events}/{self.max_spool_events})."
            )
        if cur_bytes + stored_bytes > self.max_spool_bytes:
            raise SpoolCapacityError(
                f"Device spool byte cap exceeded ({cur_bytes + stored_bytes} > {self.max_spool_bytes})."
            )

        expires_iso = (ts + timedelta(seconds=self.retention_seconds)).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO buffered_events
                    (kind, idempotency_key, site_id, sensor_id, payload_nonce, payload_ciphertext,
                     blob_nonce, blob_ciphertext, content_type, stored_bytes, attempts, created_at, expires_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)
                """,
                (
                    kind,
                    idempotency_key,
                    site_id,
                    sensor_id,
                    p_nonce,
                    p_ct,
                    b_nonce,
                    b_ct,
                    content_type,
                    stored_bytes,
                    ts.isoformat(),
                    expires_iso,
                ),
            )
            return int(cur.lastrowid)

    def _decrypt_row(self, row: sqlite3.Row) -> Dict[str, Any]:
        aad_base = f"{row['site_id']}:{row['idempotency_key']}".encode("utf-8")
        payload_bytes = self._decrypt_blob(
            bytes(row["payload_nonce"]),
            bytes(row["payload_ciphertext"]),
            aad=b"payload:" + aad_base,
        )
        blob: Optional[bytes] = None
        if row["blob_ciphertext"] is not None and row["blob_nonce"] is not None:
            blob = self._decrypt_blob(
                bytes(row["blob_nonce"]),
                bytes(row["blob_ciphertext"]),
                aad=b"blob:" + aad_base,
            )
        return {
            "seq": int(row["seq"]),
            "kind": str(row["kind"]),
            "idempotency_key": str(row["idempotency_key"]),
            "site_id": str(row["site_id"]),
            "sensor_id": str(row["sensor_id"]),
            "payload": json.loads(payload_bytes.decode("utf-8")),
            "blob_bytes": blob,
            "content_type": row["content_type"],
            "attempts": int(row["attempts"]),
        }

    def list_pending(self, limit: int = 100) -> List[Dict[str, Any]]:
        self.prune_expired()
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM buffered_events ORDER BY seq ASC LIMIT ?",
                (limit,),
            ).fetchall()
        return [self._decrypt_row(r) for r in rows]

    def count_pending(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM buffered_events").fetchone()
            return int(row["cnt"]) if row else 0

    def delete_seq(self, seq: int) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM buffered_events WHERE seq = ?", (seq,))

    def mark_retry_error(self, seq: int, error: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE buffered_events SET attempts = attempts + 1, last_error = ? WHERE seq = ?",
                (error[:500], seq),
            )

    def record_dead_letter(
        self,
        *,
        kind: Literal["signal", "upload"],
        site_id: str,
        sensor_id: str,
        payload: Dict[str, Any],
        idempotency_key: str,
        http_status: int,
        error_detail: str,
        blob_bytes: Optional[bytes] = None,
        content_type: Optional[str] = None,
        attempts: int = 1,
        from_pending_seq: Optional[int] = None,
        now: Optional[datetime] = None,
    ) -> int:
        ts = now or datetime.now(timezone.utc)
        self.prune_expired(now=ts)
        aad_base = f"{site_id}:{idempotency_key}".encode("utf-8")
        p_nonce, p_ct = self._encrypt_blob(
            json.dumps(payload, default=str).encode("utf-8"),
            aad=b"payload:" + aad_base,
        )
        b_nonce: Optional[bytes] = None
        b_ct: Optional[bytes] = None
        stored_bytes = len(p_ct)
        if blob_bytes is not None:
            b_nonce, b_ct = self._encrypt_blob(blob_bytes, aad=b"blob:" + aad_base)
            stored_bytes += len(b_ct)

        if from_pending_seq is None:
            cur_events, cur_bytes = self.current_usage()
            if cur_events + 1 > self.max_spool_events or cur_bytes + stored_bytes > self.max_spool_bytes:
                raise SpoolCapacityError("Device spool cap exceeded while storing dead-letter event.")

        expires_iso = (ts + timedelta(seconds=self.dead_letter_retention_seconds)).isoformat()
        with self._connect() as conn:
            if from_pending_seq is not None:
                conn.execute("DELETE FROM buffered_events WHERE seq = ?", (from_pending_seq,))
            cur = conn.execute(
                """
                INSERT OR REPLACE INTO dead_letter_events
                    (kind, idempotency_key, site_id, sensor_id, payload_nonce, payload_ciphertext,
                     blob_nonce, blob_ciphertext, content_type, stored_bytes, http_status, error_detail,
                     attempts, rejected_at, expires_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    kind,
                    idempotency_key,
                    site_id,
                    sensor_id,
                    p_nonce,
                    p_ct,
                    b_nonce,
                    b_ct,
                    content_type,
                    stored_bytes,
                    int(http_status),
                    error_detail[:500],
                    int(attempts),
                    ts.isoformat(),
                    expires_iso,
                ),
            )
            return int(cur.lastrowid)

    def count_dead_letters(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM dead_letter_events").fetchone()
            return int(row["cnt"]) if row else 0

    def list_dead_letters(self, limit: int = 100) -> List[DeadLetterItem]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM dead_letter_events ORDER BY seq ASC LIMIT ?",
                (limit,),
            ).fetchall()
        out: List[DeadLetterItem] = []
        for r in rows:
            dec = self._decrypt_row(r)
            out.append(
                DeadLetterItem(
                    seq=int(r["seq"]),
                    kind=str(r["kind"]),
                    idempotency_key=str(r["idempotency_key"]),
                    site_id=str(r["site_id"]),
                    sensor_id=str(r["sensor_id"]),
                    http_status=int(r["http_status"]),
                    error_detail=str(r["error_detail"]),
                    rejected_at=str(r["rejected_at"]),
                    expires_at=str(r["expires_at"]),
                    payload=dec["payload"],
                )
            )
        return out


class DeviceAgentClient:
    """Edge client with encrypted offline spool, FIFO replay, and 4xx dead-letter handling."""

    def __init__(
        self,
        *,
        site_id: str,
        sensor_key: str,
        spool_path: Path,
        transport: AgentTransport,
        encryption_key: Optional[str] = None,
        max_spool_bytes: int = 50 * 1024 * 1024,
        max_spool_events: int = 5000,
        retention_seconds: int = 7 * 86400,
        dead_letter_retention_seconds: int = 14 * 86400,
    ) -> None:
        self.site_id = site_id
        self.sensor_key = sensor_key
        self.spool = LocalEventSpool(
            spool_path,
            encryption_key=encryption_key,
            max_spool_bytes=max_spool_bytes,
            max_spool_events=max_spool_events,
            retention_seconds=retention_seconds,
            dead_letter_retention_seconds=dead_letter_retention_seconds,
        )
        self.transport = transport

    def send_or_buffer_upload(
        self,
        *,
        sensor_id: str,
        media_kind: MediaKind,
        content: bytes,
        content_type: str,
        pass_id: Optional[str] = None,
        is_synthetic: bool = False,
        captured_at: Optional[datetime] = None,
        metadata: Optional[Dict[str, Any]] = None,
        idempotency_key: Optional[str] = None,
    ) -> tuple[bool, Optional[Dict[str, Any]]]:
        """Try uploading immediately ONLY if queue is empty; encrypt & spool offline or dead-letter 4xx."""
        idem_key = idempotency_key or f"agent-{self.site_id}-{uuid.uuid4().hex[:16]}"
        cap_iso = (captured_at or datetime.now(timezone.utc)).isoformat()
        data: Dict[str, str] = {
            "media_kind": media_kind,
            "site_id": self.site_id,
            "sensor_id": sensor_id,
            "is_synthetic": "true" if is_synthetic else "false",
            "captured_at": cap_iso,
            "metadata_json": json.dumps(metadata or {}),
        }
        if pass_id:
            data["pass_id"] = pass_id

        if self.spool.count_pending() > 0:
            self.spool.enqueue(
                kind="upload",
                site_id=self.site_id,
                sensor_id=sensor_id,
                payload=data,
                idempotency_key=idem_key,
                blob_bytes=content,
                content_type=content_type,
            )
            self.flush_pending()
            return False, None

        try:
            code, body = self.transport.post_upload(
                headers={"X-Sensor-Key": self.sensor_key, "Idempotency-Key": idem_key},
                data=data,
                content=content,
                content_type=content_type,
            )
            if 200 <= code < 300:
                return True, body
            if _is_permanent_4xx(code):
                self.spool.record_dead_letter(
                    kind="upload",
                    site_id=self.site_id,
                    sensor_id=sensor_id,
                    payload=data,
                    idempotency_key=idem_key,
                    http_status=code,
                    error_detail=str(body.get("detail", body)),
                    blob_bytes=content,
                    content_type=content_type,
                )
                return False, body
            self.spool.enqueue(
                kind="upload",
                site_id=self.site_id,
                sensor_id=sensor_id,
                payload=data,
                idempotency_key=idem_key,
                blob_bytes=content,
                content_type=content_type,
            )
            return False, body
        except (httpx.HTTPError, ConnectionError, TimeoutError, OSError):
            self.spool.enqueue(
                kind="upload",
                site_id=self.site_id,
                sensor_id=sensor_id,
                payload=data,
                idempotency_key=idem_key,
                blob_bytes=content,
                content_type=content_type,
            )
            return False, None

    def send_or_buffer_signal(
        self,
        signal: ModuleSignal,
        *,
        idempotency_key: Optional[str] = None,
    ) -> tuple[bool, Optional[Dict[str, Any]]]:
        """Try sending ModuleSignal immediately when backlog empty; spool offline or dead-letter 4xx."""
        idem_key = idempotency_key or f"sig-{signal.signal_id}"
        payload = json.loads(signal.model_dump_json())

        if self.spool.count_pending() > 0:
            self.spool.enqueue(
                kind="signal",
                site_id=signal.site_id,
                sensor_id=signal.sensor_id,
                payload=payload,
                idempotency_key=idem_key,
            )
            self.flush_pending()
            return False, None

        try:
            code, body = self.transport.post_signal(
                headers={"X-Sensor-Key": self.sensor_key, "Idempotency-Key": idem_key},
                payload=payload,
            )
            if 200 <= code < 300:
                return True, body
            if _is_permanent_4xx(code):
                self.spool.record_dead_letter(
                    kind="signal",
                    site_id=signal.site_id,
                    sensor_id=signal.sensor_id,
                    payload=payload,
                    idempotency_key=idem_key,
                    http_status=code,
                    error_detail=str(body.get("detail", body)),
                )
                return False, body
            self.spool.enqueue(
                kind="signal",
                site_id=signal.site_id,
                sensor_id=signal.sensor_id,
                payload=payload,
                idempotency_key=idem_key,
            )
            return False, body
        except (httpx.HTTPError, ConnectionError, TimeoutError, OSError):
            self.spool.enqueue(
                kind="signal",
                site_id=signal.site_id,
                sensor_id=signal.sensor_id,
                payload=payload,
                idempotency_key=idem_key,
            )
            return False, None

    def flush_pending(self, limit: int = 100) -> FlushReport:
        """Flush buffered events strictly in FIFO order; dead-letter permanent 4xx rejections."""
        rows = self.spool.list_pending(limit=limit)
        attempted = 0
        succeeded = 0
        dead_lettered = 0
        stopped_offline = False
        uploaded_keys: List[str] = []

        for row in rows:
            attempted += 1
            seq = int(row["seq"])
            idem_key = str(row["idempotency_key"])
            payload = row["payload"]
            headers = {"X-Sensor-Key": self.sensor_key, "Idempotency-Key": idem_key}

            try:
                if row["kind"] == "upload":
                    code, body = self.transport.post_upload(
                        headers=headers,
                        data=payload,
                        content=bytes(row["blob_bytes"] or b""),
                        content_type=str(row["content_type"] or "application/octet-stream"),
                    )
                else:
                    code, body = self.transport.post_signal(headers=headers, payload=payload)
            except (httpx.HTTPError, ConnectionError, TimeoutError, OSError) as exc:
                self.spool.mark_retry_error(seq, str(exc))
                stopped_offline = True
                break

            if 200 <= code < 300:
                self.spool.delete_seq(seq)
                succeeded += 1
                uploaded_keys.append(idem_key)
            elif _is_permanent_4xx(code):
                self.spool.record_dead_letter(
                    kind=row["kind"],
                    site_id=row["site_id"],
                    sensor_id=row["sensor_id"],
                    payload=payload,
                    idempotency_key=idem_key,
                    http_status=code,
                    error_detail=str(body.get("detail", body)),
                    blob_bytes=row["blob_bytes"],
                    content_type=row["content_type"],
                    attempts=row["attempts"] + 1,
                    from_pending_seq=seq,
                )
                dead_lettered += 1
            else:
                self.spool.mark_retry_error(seq, f"HTTP {code}: {body}")
                stopped_offline = True
                break

        return FlushReport(
            attempted=attempted,
            succeeded=succeeded,
            dead_lettered=dead_lettered,
            stopped_offline=stopped_offline,
            remaining_queued=self.spool.count_pending(),
            uploaded_keys=uploaded_keys,
        )
