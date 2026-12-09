"""Standalone worker consumer processing Redis/memory queued ingestion jobs.

Features:
- Decrypts transient job payload in-memory only.
- Executes stub analyzers via IngestionWorker and runs pass assessment via ingest_fn.
- Persists MinIO/ObjectStorage evidence ONLY when the resulting pass is flagged.
- Implements exponential-backoff retries and moves exhausted jobs to DLQ.
"""

import logging
import signal
import time
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, Optional

from sqlalchemy.orm import Session

from services.common.config import get_settings, load_pilot_site_config
from services.common.database import EvidenceRecord, IngestIdempotencyRecord
from services.common.schemas import Evidence, ModuleSignal, RiskEvent
from services.common.staging import PassStagingBuffer
from services.common.storage import ObjectStorage

from .pipeline import IngestionWorker
from .queue import AnalysisQueue, QueuedAnalysisJob, create_analysis_queue, decrypt_job_payload
from .stubs import WorkerAnalysisJob

logger = logging.getLogger("krsip.worker.consumer")

_MEDIA_TYPE_MAP = {
    "image": "context_image",
    "thermal_frame": "thermal_frame",
    "video": "video_clip",
    "audio": "audio_clip",
}

IngestSignalFn = Callable[
    [Session, ModuleSignal, PassStagingBuffer, bool],
    tuple[RiskEvent, bool, str],
]


class AnalysisWorkerConsumer:
    """Consumes queued analysis jobs off the API request path with retries & DLQ."""

    def __init__(
        self,
        *,
        queue: AnalysisQueue,
        session_factory: Callable[[], Session],
        staging_buffer: PassStagingBuffer,
        object_storage: ObjectStorage,
        ingest_signal_fn: IngestSignalFn,
        worker: Optional[IngestionWorker] = None,
        base_retry_delay_seconds: float = 0.05,
    ) -> None:
        self.queue = queue
        self.session_factory = session_factory
        self.staging_buffer = staging_buffer
        self.object_storage = object_storage
        self.ingest_signal_fn = ingest_signal_fn
        self.worker = worker or IngestionWorker()
        self.base_retry_delay_seconds = base_retry_delay_seconds

    def process_job(self, job: QueuedAnalysisJob) -> Dict[str, Any]:
        """Idempotently execute a queued analysis job, returning status summary."""
        with self.session_factory() as db:
            idem_row = (
                db.query(IngestIdempotencyRecord)
                .filter(
                    IngestIdempotencyRecord.site_id == job.site_id,
                    IngestIdempotencyRecord.idempotency_key == job.idempotency_key,
                )
                .first()
            )
            if idem_row is not None:
                from services.api.main import UploadIngestResponse

                prior = UploadIngestResponse.model_validate_json(idem_row.response_json)
                if prior.status == "completed":
                    replayed_summary = {
                        "job_id": job.job_id,
                        "pass_id": job.pass_id,
                        "site_id": job.site_id,
                        "status": "completed",
                        "idempotent_replay": True,
                        "attempt": job.attempt,
                        "persisted": prior.persisted,
                        "pass_status": prior.pass_status,
                        "risk_event_id": str(prior.risk_event.event_id) if prior.risk_event else None,
                        "risk_level": prior.risk_event.risk_level if prior.risk_event else None,
                        "signal_ids": list(prior.signal_ids),
                        "modules": list(prior.modules),
                    }
                    self.queue.set_job_status(job.job_id, replayed_summary)
                    return replayed_summary

        raw_bytes, job_metadata = decrypt_job_payload(job)
        analysis_job = WorkerAnalysisJob(
            pass_id=job.pass_id,
            site_id=job.site_id,
            sensor_id=job.sensor_id,
            media_kind=job.media_kind,
            sha256=job.sha256,
            size_bytes=job.size_bytes,
            captured_at=job.captured_at,
            is_synthetic=job.is_synthetic,
            metadata=job_metadata,
        )
        stub_signals = self.worker.analyze(analysis_job)

        risk_event: Optional[RiskEvent] = None
        persisted = False
        pass_status = "staged"
        now_utc = datetime.now(timezone.utc)
        site_cfg = load_pilot_site_config()
        ttl_expires_at = now_utc + timedelta(days=site_cfg.retention.media_ttl_days)

        with self.session_factory() as db:
            for sig in stub_signals:
                risk_event, persisted, pass_status = self.ingest_signal_fn(
                    db, sig, self.staging_buffer, job.is_synthetic
                )

            if persisted and risk_event is not None:
                existing_ev = (
                    db.query(EvidenceRecord)
                    .filter(
                        EvidenceRecord.event_id == str(risk_event.event_id),
                        EvidenceRecord.sha256 == job.sha256,
                    )
                    .first()
                )
                if existing_ev is None:
                    clean_site = "".join(c for c in job.site_id if c.isalnum() or c in "-_") or "site"
                    clean_pass = "".join(c for c in job.pass_id if c.isalnum() or c in "-_") or "pass"
                    object_key = (
                        f"{clean_site}/{clean_pass}/"
                        f"{job.media_kind}_{job.sha256[:12]}_{uuid.uuid4().hex[:8]}.{job.safe_extension}"
                    )
                    stored = self.object_storage.put_bytes(
                        object_key=object_key,
                        data=raw_bytes,
                        content_type=job.canonical_mime,
                    )
                    ev_id = uuid.uuid4()
                    ev_record = EvidenceRecord(
                        evidence_id=str(ev_id),
                        event_id=str(risk_event.event_id),
                        signal_id=str(stub_signals[0].signal_id) if stub_signals else None,
                        site_id=job.site_id,
                        module=stub_signals[0].module if stub_signals else "anpr",
                        media_type=_MEDIA_TYPE_MAP[job.media_kind],
                        bucket=stored.bucket,
                        object_key=stored.object_key,
                        content_type=stored.content_type,
                        size_bytes=stored.size_bytes,
                        sha256=stored.sha256,
                        expires_at=ttl_expires_at,
                    )
                    db.add(ev_record)
                    ev_model = Evidence(
                        evidence_id=ev_id,
                        event_id=risk_event.event_id,
                        signal_id=stub_signals[0].signal_id if stub_signals else None,
                        site_id=job.site_id,
                        module=ev_record.module,
                        media_type=ev_record.media_type,  # type: ignore[arg-type]
                        bucket=stored.bucket,
                        object_key=stored.object_key,
                        content_type=stored.content_type,
                        size_bytes=stored.size_bytes,
                        sha256=stored.sha256,
                        expires_at=ttl_expires_at,
                    )
                    risk_event.evidence = list(risk_event.evidence) + [ev_model]
                    db.commit()

            # Update cached idempotency response cleanly (still holding NO plaintext plates)
            idem_row = (
                db.query(IngestIdempotencyRecord)
                .filter(
                    IngestIdempotencyRecord.site_id == job.site_id,
                    IngestIdempotencyRecord.idempotency_key == job.idempotency_key,
                )
                .first()
            )
            if idem_row is not None:
                from services.api.main import UploadIngestResponse, _sanitized_payload_json

                safe_event_copy: Optional[RiskEvent] = None
                if risk_event is not None:
                    safe_event_copy = RiskEvent.model_validate_json(_sanitized_payload_json(risk_event))
                resp_obj = UploadIngestResponse(
                    job_id=job.job_id,
                    pass_id=job.pass_id,
                    site_id=job.site_id,
                    media_kind=job.media_kind,
                    canonical_mime=job.canonical_mime,
                    sha256=job.sha256,
                    size_bytes=job.size_bytes,
                    idempotency_key=job.idempotency_key,
                    replayed=False,
                    persisted=persisted,
                    pass_status=pass_status,
                    status="completed",
                    is_synthetic=job.is_synthetic,
                    signal_ids=[str(s.signal_id) for s in stub_signals],
                    modules=[s.module for s in stub_signals],
                    risk_event=safe_event_copy,
                )
                idem_row.response_json = resp_obj.model_dump_json()
                db.commit()

        status_summary = {
            "job_id": job.job_id,
            "pass_id": job.pass_id,
            "site_id": job.site_id,
            "status": "completed",
            "idempotent_replay": False,
            "attempt": job.attempt,
            "persisted": persisted,
            "pass_status": pass_status,
            "risk_event_id": str(risk_event.event_id) if (persisted and risk_event) else None,
            "risk_level": risk_event.risk_level if risk_event else None,
            "signal_ids": [str(s.signal_id) for s in stub_signals],
            "modules": [s.module for s in stub_signals],
        }
        self.queue.set_job_status(job.job_id, status_summary)
        return status_summary

    def process_next(self, *, timeout_seconds: int = 0) -> Optional[Dict[str, Any]]:
        job = self.queue.dequeue(timeout_seconds=timeout_seconds)
        if job is None:
            return None
        try:
            summary = self.process_job(job)
            self.queue.ack(job.job_id)
            return summary
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            logger.warning(
                "Analysis job %s failed (attempt %d/%d): %s",
                job.job_id,
                job.attempt,
                job.max_retries,
                err_msg,
            )
            if job.attempt < job.max_retries:
                delay = self.base_retry_delay_seconds * (2 ** job.attempt)
                self.queue.schedule_retry(job, delay_seconds=delay, error=err_msg)
                return {
                    "job_id": job.job_id,
                    "status": "retry_scheduled",
                    "attempt": job.attempt + 1,
                    "last_error": err_msg,
                }
            self.queue.send_to_dlq(job, error=err_msg)
            return {
                "job_id": job.job_id,
                "status": "dead_lettered",
                "attempt": job.attempt,
                "last_error": err_msg,
            }

    def drain_available(self, *, max_jobs: int = 100) -> list[Dict[str, Any]]:
        results: list[Dict[str, Any]] = []
        for _ in range(max_jobs):
            self.queue.promote_due_retries()
            res = self.process_next(timeout_seconds=0)
            if res is None:
                break
            results.append(res)
        return results


def main() -> None:
    """CLI entrypoint for dedicated worker process (`python -m services.worker.consumer`)."""
    from services.api.main import SessionLocal, _ingest_signal_for_pass
    from services.common.staging import create_staging_buffer
    from services.common.storage import create_object_storage

    settings = get_settings()
    consumer = AnalysisWorkerConsumer(
        queue=create_analysis_queue(settings),
        session_factory=SessionLocal,
        staging_buffer=create_staging_buffer(settings),
        object_storage=create_object_storage(settings),
        ingest_signal_fn=lambda db, sig, sb, is_syn: _ingest_signal_for_pass(
            db, sig, sb, is_synthetic=is_syn
        ),
    )

    running = True

    def _stop(_signum, _frame) -> None:
        nonlocal running
        running = False

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)

    while running:
        processed = consumer.process_next(timeout_seconds=1)
        if processed is None:
            time.sleep(0.1)


if __name__ == "__main__":
    main()
