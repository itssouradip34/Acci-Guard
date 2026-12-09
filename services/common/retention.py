"""Retention & purge job for expired flagged-vehicle evidence and idempotency records.

Deletes expired evidence blobs from MinIO/object storage, removes expired EvidenceRecord
and IngestIdempotencyRecord rows from PostgreSQL/SQLite, and preserves tamper-evident
AuditLogRecord entries (audit logs are never cascade-deleted).
"""

import json
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session

from services.common.database import (
    AuditLogRecord,
    EvidenceRecord,
    IngestIdempotencyRecord,
)
from services.common.security import sign_audit_payload
from services.common.storage import ObjectStorage


def purge_expired_evidence(
    db: Session,
    storage: ObjectStorage,
    *,
    now: Optional[datetime] = None,
    actor_id: str = "system_retention",
    actor_role: str = "system",
) -> Dict[str, Any]:
    """Remove expired evidence objects/rows and expired ingest idempotency records."""
    cutoff = now or datetime.now(timezone.utc)
    if cutoff.tzinfo is None:
        cutoff = cutoff.replace(tzinfo=timezone.utc)

    expired_rows: List[EvidenceRecord] = (
        db.query(EvidenceRecord)
        .filter(EvidenceRecord.expires_at <= cutoff)
        .order_by(EvidenceRecord.expires_at.asc())
        .all()
    )

    purged_ids: List[str] = []
    purged_keys: List[str] = []
    for row in expired_rows:
        storage.delete_object(row.object_key)
        purged_ids.append(row.evidence_id)
        purged_keys.append(row.object_key)
        db.delete(row)

    purged_idem_count = (
        db.query(IngestIdempotencyRecord)
        .filter(IngestIdempotencyRecord.expires_at <= cutoff)
        .delete(synchronize_session=False)
    )

    audit_time = datetime.now(timezone.utc)
    details = {
        "cutoff": cutoff.isoformat(),
        "purged_count": len(purged_ids),
        "purged_idempotency_count": int(purged_idem_count or 0),
        "purged_evidence_ids": purged_ids,
        "purged_object_keys": purged_keys,
    }
    hmac_sig = sign_audit_payload(
        actor_id=actor_id,
        actor_role=actor_role,
        action="evidence_retention_purge",
        target_type="evidence",
        target_id=purged_ids[0] if len(purged_ids) == 1 else None,
        details=details,
        created_at_iso=audit_time.isoformat(),
    )
    db.add(
        AuditLogRecord(
            audit_id=str(uuid.uuid4()),
            actor_id=actor_id,
            actor_role=actor_role,
            action="evidence_retention_purge",
            target_type="evidence",
            target_id=purged_ids[0] if len(purged_ids) == 1 else None,
            details_json=json.dumps(details, default=str),
            hmac_signature=hmac_sig,
            created_at=audit_time,
        )
    )
    db.commit()

    return {
        "cutoff": cutoff.isoformat(),
        "purged_count": len(purged_ids),
        "purged_idempotency_count": int(purged_idem_count or 0),
        "purged_evidence_ids": purged_ids,
        "purged_object_keys": purged_keys,
    }


def main() -> None:
    """CLI entrypoint for scheduled cron/container evidence retention purge."""
    from services.common.database import SessionLocal
    from services.common.storage import create_object_storage

    storage = create_object_storage()
    with SessionLocal() as db:
        result = purge_expired_evidence(db, storage)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
