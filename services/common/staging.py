"""TTL pass-staging buffer for multi-signal correlation before flagged-only DB persistence.

Holds signals for an in-flight (site_id, pass_id) until either all expected
modules in the site's sensor_inventory report or the TTL expires.
Unflagged passes are never written to Postgres or MinIO.
Plate values are encrypted (AES-256-GCM + keyed HMAC) before being written to Redis
so no plaintext plate strings exist in the staging buffer.
"""

import json
import time
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple

from services.common.config import AppSettings, get_settings
from services.common.crypto import decrypt_plate, encrypt_plate
from services.common.schemas import ModuleSignal


def serialize_staged_signal(signal: ModuleSignal) -> str:
    """Serialize a staged ModuleSignal with any plaintext plate encrypted & stripped."""
    payload: Dict[str, Any] = json.loads(signal.model_dump_json())
    raw_plate = signal.plate
    if not raw_plate and isinstance(signal.metadata, dict):
        meta_plate = signal.metadata.get("plate")
        if isinstance(meta_plate, str):
            raw_plate = meta_plate

    payload["plate"] = None
    if isinstance(payload.get("metadata"), dict) and "plate" in payload["metadata"]:
        payload["metadata"] = {k: v for k, v in payload["metadata"].items() if k != "plate"}

    envelope: Dict[str, Any] = {"signal": payload}
    if raw_plate and raw_plate != "UNREADABLE":
        enc = encrypt_plate(raw_plate)
        envelope["plate_enc"] = {
            "ciphertext_b64": enc.ciphertext_b64,
            "nonce_b64": enc.nonce_b64,
            "key_id": enc.key_id,
            "hmac_hex": enc.hmac_hex,
            "hmac_key_id": enc.hmac_key_id,
        }
    elif raw_plate == "UNREADABLE":
        envelope["plate_unreadable"] = True
    return json.dumps(envelope, separators=(",", ":"))


def deserialize_staged_signal(raw: str) -> ModuleSignal:
    """Deserialize staged envelope and decrypt plate in-memory for pass correlation."""
    data = json.loads(raw)
    if "signal" not in data:
        return ModuleSignal.model_validate(data)
    sig_dict = dict(data["signal"])
    if data.get("plate_unreadable"):
        sig_dict["plate"] = "UNREADABLE"
    elif "plate_enc" in data:
        pe = data["plate_enc"]
        sig_dict["plate"] = decrypt_plate(
            pe["ciphertext_b64"],
            pe["nonce_b64"],
            pe["key_id"],
        )
    return ModuleSignal.model_validate(sig_dict)


class PassStagingBuffer(ABC):
    @abstractmethod
    def stage_signal(self, signal: ModuleSignal, ttl_seconds: int) -> List[ModuleSignal]:
        """Add a signal to the pass buffer with TTL and return all signals staged for the pass."""

    @abstractmethod
    def pop_pass(self, site_id: str, pass_id: str) -> List[ModuleSignal]:
        """Remove and return all staged signals for (site_id, pass_id)."""

    @abstractmethod
    def collect_expired(self, now_ts: Optional[float] = None) -> List[Tuple[str, str, List[ModuleSignal]]]:
        """Pop and return expired (site_id, pass_id, signals) entries for timeout finalization."""

    @abstractmethod
    def health_check(self) -> bool:
        """Return True if staging backend is reachable."""


class MemoryPassStagingBuffer(PassStagingBuffer):
    """In-process TTL buffer for unit tests and local non-Redis execution."""

    def __init__(self) -> None:
        self._entries: Dict[tuple[str, str], tuple[float, List[str]]] = {}

    def stage_signal(self, signal: ModuleSignal, ttl_seconds: int) -> List[ModuleSignal]:
        key = (signal.site_id, signal.pass_id)
        now = time.time()
        existing = self._entries.get(key)
        raw_items = list(existing[1]) if existing else []
        decoded = [deserialize_staged_signal(r) for r in raw_items]
        if not any(s.signal_id == signal.signal_id for s in decoded):
            raw_items.append(serialize_staged_signal(signal))
            decoded.append(signal)
        self._entries[key] = (now + ttl_seconds, raw_items)
        return decoded

    def pop_pass(self, site_id: str, pass_id: str) -> List[ModuleSignal]:
        item = self._entries.pop((site_id, pass_id), None)
        return [deserialize_staged_signal(r) for r in item[1]] if item else []

    def collect_expired(self, now_ts: Optional[float] = None) -> List[Tuple[str, str, List[ModuleSignal]]]:
        now = now_ts if now_ts is not None else time.time()
        expired_keys = [k for k, (deadline, _sigs) in self._entries.items() if deadline <= now]
        out: List[Tuple[str, str, List[ModuleSignal]]] = []
        for site_id, pass_id in expired_keys:
            sigs = self.pop_pass(site_id, pass_id)
            if sigs:
                out.append((site_id, pass_id, sigs))
        return out

    def health_check(self) -> bool:
        return True


class RedisPassStagingBuffer(PassStagingBuffer):
    """Redis-backed TTL staging buffer with encrypted plates and expiration deadline ZSET."""

    DEADLINES_ZSET = "krsip:staging:deadlines"

    def __init__(self, redis_url: str) -> None:
        import redis

        self.client = redis.Redis.from_url(redis_url, decode_responses=True)

    @staticmethod
    def _pass_key(site_id: str, pass_id: str) -> str:
        return f"krsip:staging:pass:{site_id}:{pass_id}"

    @staticmethod
    def _member_key(site_id: str, pass_id: str) -> str:
        return json.dumps([site_id, pass_id])

    def stage_signal(self, signal: ModuleSignal, ttl_seconds: int) -> List[ModuleSignal]:
        key = self._pass_key(signal.site_id, signal.pass_id)
        member = self._member_key(signal.site_id, signal.pass_id)
        deadline = time.time() + ttl_seconds

        raw_list = self.client.lrange(key, 0, -1)
        signals = [deserialize_staged_signal(item) for item in raw_list]
        if not any(s.signal_id == signal.signal_id for s in signals):
            self.client.rpush(key, serialize_staged_signal(signal))
            signals.append(signal)
        self.client.expire(key, max(30, ttl_seconds * 4))
        self.client.zadd(self.DEADLINES_ZSET, {member: deadline})
        return signals

    def pop_pass(self, site_id: str, pass_id: str) -> List[ModuleSignal]:
        key = self._pass_key(site_id, pass_id)
        member = self._member_key(site_id, pass_id)
        raw_list = self.client.lrange(key, 0, -1)
        self.client.delete(key)
        self.client.zrem(self.DEADLINES_ZSET, member)
        return [deserialize_staged_signal(item) for item in raw_list]

    def collect_expired(self, now_ts: Optional[float] = None) -> List[Tuple[str, str, List[ModuleSignal]]]:
        now = now_ts if now_ts is not None else time.time()
        expired_members = self.client.zrangebyscore(self.DEADLINES_ZSET, "-inf", now)
        out: List[Tuple[str, str, List[ModuleSignal]]] = []
        for m in expired_members:
            try:
                site_id, pass_id = json.loads(m)
            except Exception:
                self.client.zrem(self.DEADLINES_ZSET, m)
                continue
            sigs = self.pop_pass(site_id, pass_id)
            if sigs:
                out.append((site_id, pass_id, sigs))
        return out

    def health_check(self) -> bool:
        try:
            return bool(self.client.ping())
        except Exception:
            return False


def create_staging_buffer(settings: Optional[AppSettings] = None) -> PassStagingBuffer:
    cfg = settings or get_settings()
    if cfg.pass_staging.lower() == "redis":
        return RedisPassStagingBuffer(cfg.redis_url)
    return MemoryPassStagingBuffer()
