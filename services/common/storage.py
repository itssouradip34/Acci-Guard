"""Object storage abstraction for flagged vehicle evidence (MinIO S3 & memory test double)."""

import hashlib
import io
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, Optional

from services.common.config import AppSettings, get_settings


@dataclass(frozen=True)
class StoredObject:
    bucket: str
    object_key: str
    content_type: str
    size_bytes: int
    sha256: str


class ObjectStorage(ABC):
    @abstractmethod
    def put_bytes(self, object_key: str, data: bytes, content_type: str) -> StoredObject:
        """Store evidence bytes and return metadata + checksum."""

    @abstractmethod
    def get_bytes(self, object_key: str) -> bytes:
        """Retrieve evidence bytes."""

    @abstractmethod
    def delete_object(self, object_key: str) -> None:
        """Delete an object (idempotent if already absent)."""

    @abstractmethod
    def exists(self, object_key: str) -> bool:
        """Check whether an object exists."""

    @abstractmethod
    def health_check(self) -> bool:
        """Return True if object storage backend is reachable."""


class MemoryObjectStorage(ObjectStorage):
    """In-memory S3 double for unit tests and local non-Docker development."""

    def __init__(self, bucket: str = "krsip-evidence") -> None:
        self.bucket = bucket
        self._objects: Dict[str, tuple[bytes, str]] = {}

    def put_bytes(self, object_key: str, data: bytes, content_type: str) -> StoredObject:
        digest = hashlib.sha256(data).hexdigest()
        self._objects[object_key] = (data, content_type)
        return StoredObject(
            bucket=self.bucket,
            object_key=object_key,
            content_type=content_type,
            size_bytes=len(data),
            sha256=digest,
        )

    def get_bytes(self, object_key: str) -> bytes:
        if object_key not in self._objects:
            raise FileNotFoundError(f"Evidence object '{object_key}' not found.")
        return self._objects[object_key][0]

    def delete_object(self, object_key: str) -> None:
        self._objects.pop(object_key, None)

    def exists(self, object_key: str) -> bool:
        return object_key in self._objects

    def health_check(self) -> bool:
        return True


class MinIOObjectStorage(ObjectStorage):
    """MinIO S3-compatible object storage backend."""

    def __init__(self, settings: Optional[AppSettings] = None) -> None:
        cfg = settings or get_settings()
        from minio import Minio

        self.bucket = cfg.minio_bucket
        self.client = Minio(
            cfg.minio_endpoint,
            access_key=cfg.minio_access_key,
            secret_key=cfg.minio_secret_key,
            secure=cfg.minio_secure,
        )
        self._bucket_ensured = False

    def ensure_bucket(self) -> None:
        if self._bucket_ensured:
            return
        if not self.client.bucket_exists(self.bucket):
            self.client.make_bucket(self.bucket)
        self._bucket_ensured = True

    def put_bytes(self, object_key: str, data: bytes, content_type: str) -> StoredObject:
        self.ensure_bucket()
        digest = hashlib.sha256(data).hexdigest()
        self.client.put_object(
            self.bucket,
            object_key,
            io.BytesIO(data),
            length=len(data),
            content_type=content_type,
        )
        return StoredObject(
            bucket=self.bucket,
            object_key=object_key,
            content_type=content_type,
            size_bytes=len(data),
            sha256=digest,
        )

    def get_bytes(self, object_key: str) -> bytes:
        resp = self.client.get_object(self.bucket, object_key)
        try:
            return resp.read()
        finally:
            resp.close()
            resp.release_conn()

    def delete_object(self, object_key: str) -> None:
        self.client.remove_object(self.bucket, object_key)

    def exists(self, object_key: str) -> bool:
        try:
            self.client.stat_object(self.bucket, object_key)
            return True
        except Exception:
            return False

    def health_check(self) -> bool:
        try:
            if not self.client.bucket_exists(self.bucket):
                self.client.make_bucket(self.bucket)
            return True
        except Exception:
            return False


def create_object_storage(settings: Optional[AppSettings] = None) -> ObjectStorage:
    cfg = settings or get_settings()
    if cfg.object_storage.lower() == "minio":
        return MinIOObjectStorage(cfg)
    return MemoryObjectStorage(bucket=cfg.minio_bucket)
