"""Milestone 2 verification tests (positive + comprehensive negative coverage):
1. test_ingest_upload_all_modalities_limits_malware_safe_and_idempotency
2. test_replay_tool_realtime_and_accelerated_with_site_and_synthetic_tag
3. test_live_frame_source_interface_webcam_rtsp_and_extensibility
4. test_device_agent_offline_buffering_and_strict_in_order_upload
5. test_worker_uses_stubs_only_and_does_not_touch_acoustic_module
Plus negative & security tests for header dimension/pixel/video bounds, memory-only
unflagged handling & tempfile cleanup, encrypted/capped/retained device spool,
4xx dead-letter queue, idempotency TTL + no plaintext plates, stub model_version +
production startup guard, and per-site rate limiting (429).
"""

import hashlib
import json
import struct
import sys
import zlib
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import List

import cv2
import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.orm import sessionmaker

from services.common.config import get_settings
from services.common.retention import purge_expired_evidence
from services.common.schemas import ModuleSignal
from services.device_agent.client import (
    AgentTransport,
    DeviceAgentClient,
    LocalEventSpool,
    SpoolCapacityError,
)
from services.worker.consumer import AnalysisWorkerConsumer
from services.worker.pipeline import IngestionWorker
from services.worker.sources import (
    CapturedFrame,
    FrameSource,
    RTSPFrameSource,
    WebcamFrameSource,
    create_frame_source,
)
from services.worker.stubs import WorkerAnalysisJob
from tools.replay import discover_replay_items, replay_recordings


def _bind_isolated_db(tmp_path: Path, monkeypatch, *, extra_env: dict[str, str] | None = None):
    db_file = tmp_path / "m2_test.db"
    monkeypatch.setenv("KRSIP_DATABASE_URL", f"sqlite:///{db_file.as_posix()}")
    monkeypatch.setenv("KRSIP_SEED_DEMO", "false")
    monkeypatch.setenv("KRSIP_OBJECT_STORAGE", "memory")
    monkeypatch.setenv("KRSIP_PASS_STAGING", "memory")
    monkeypatch.setenv("KRSIP_MAINTENANCE_INTERVAL_SECONDS", "0")
    monkeypatch.setenv("KRSIP_WORKER_MODE", "stub")
    monkeypatch.setenv(
        "KRSIP_PLATE_ENCRYPTION_KEY",
        "MDEyMzQ1Njc4OWFiY2RlZjAxMjM0NTY3ODlhYmNkZWY=",
    )
    monkeypatch.setenv("KRSIP_PLATE_ENCRYPTION_KEY_ID", "krsip-plate-enc-test-v1")
    monkeypatch.setenv(
        "KRSIP_PLATE_HMAC_KEY",
        "ZmVkY2JhOTg3NjU0MzIxMGZlZGNiYTk4NzY1NDMyMTA=",
    )
    monkeypatch.setenv("KRSIP_PLATE_HMAC_KEY_ID", "krsip-plate-hmac-test-v1")
    monkeypatch.setenv(
        "KRSIP_DEVICE_SPOOL_KEY",
        "YWJjZGVmMDEyMzQ1Njc4OWFiY2RlZjAxMjM0NTY3ODk=",
    )
    if extra_env:
        for k, v in extra_env.items():
            monkeypatch.setenv(k, v)
    get_settings.cache_clear()

    import services.api.main as api_main
    import services.common.database as db_mod

    test_engine = db_mod.create_db_engine(f"sqlite:///{db_file.as_posix()}")
    db_mod.engine = test_engine
    db_mod.SessionLocal = sessionmaker(
        bind=test_engine, autoflush=False, autocommit=False, expire_on_commit=False
    )
    api_main.SessionLocal = db_mod.SessionLocal
    return db_file, db_mod, api_main


def _drain_worker(app, db_mod, api_main):
    consumer = AnalysisWorkerConsumer(
        queue=app.state.analysis_queue,
        session_factory=db_mod.SessionLocal,
        staging_buffer=app.state.staging_buffer,
        object_storage=app.state.object_storage,
        ingest_signal_fn=lambda db_s, sig, sb, is_syn: api_main._ingest_signal_for_pass(
            db_s, sig, sb, is_synthetic=is_syn
        ),
        base_retry_delay_seconds=0.0,
    )
    return {item["job_id"]: item for item in consumer.drain_available()}


def _make_jpeg_bytes(width: int = 96, height: int = 64) -> bytes:
    img = np.zeros((height, width, 3), dtype=np.uint8)
    cv2.rectangle(img, (4, 4), (max(5, width - 4), max(5, height - 4)), (200, 180, 120), 2)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def _make_png_bytes(width: int = 80, height: int = 60) -> bytes:
    img = np.full((height, width, 3), 140, dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def _make_fake_png_header_bytes(width: int, height: int) -> bytes:
    """Tiny valid-magic PNG with custom IHDR dimensions (simulates decompression bomb header)."""
    ihdr_data = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    ihdr_crc = zlib.crc32(b"IHDR" + ihdr_data) & 0xFFFFFFFF
    ihdr_chunk = struct.pack(">I", len(ihdr_data)) + b"IHDR" + ihdr_data + struct.pack(">I", ihdr_crc)
    idat_payload = zlib.compress(b"\x00\x00\x00\x00")
    idat_crc = zlib.crc32(b"IDAT" + idat_payload) & 0xFFFFFFFF
    idat_chunk = struct.pack(">I", len(idat_payload)) + b"IDAT" + idat_payload + struct.pack(">I", idat_crc)
    iend_crc = zlib.crc32(b"IEND") & 0xFFFFFFFF
    iend_chunk = struct.pack(">I", 0) + b"IEND" + struct.pack(">I", iend_crc)
    return b"\x89PNG\r\n\x1a\n" + ihdr_chunk + idat_chunk + iend_chunk


def _make_wav_bytes(data_size: int = 1600) -> bytes:
    return (
        b"RIFF"
        + (36 + data_size).to_bytes(4, "little")
        + b"WAVEfmt "
        + (16).to_bytes(4, "little")
        + (1).to_bytes(2, "little")
        + (1).to_bytes(2, "little")
        + (16000).to_bytes(4, "little")
        + (32000).to_bytes(4, "little")
        + (2).to_bytes(2, "little")
        + (16).to_bytes(2, "little")
        + b"data"
        + data_size.to_bytes(4, "little")
        + (b"\x00" * data_size)
    )


def _bmff_box(box_type: bytes, payload: bytes) -> bytes:
    return struct.pack(">I", 8 + len(payload)) + box_type + payload


def _make_mp4_bytes(width: int = 320, height: int = 240, duration_seconds: float = 2.0) -> bytes:
    """Build valid ISO-BMFF MP4 container bytes with mvhd duration & tkhd resolution headers."""
    ftyp = _bmff_box(b"ftyp", b"mp42\x00\x00\x00\x00mp42isom")
    timescale = 1000
    duration = int(duration_seconds * timescale)
    # version=0 mvhd: 4B flags + 4B create + 4B mod + 4B timescale + 4B duration + 80B rest = 100B
    mvhd_payload = struct.pack(">IIIII", 0, 0, 0, timescale, duration) + (b"\x00" * 80)
    # version=0 tkhd: 76B prefix + width(16.16 fixed) + height(16.16 fixed) = 84B
    tkhd_payload = (b"\x00" * 76) + struct.pack(">II", width << 16, height << 16)
    trak = _bmff_box(b"trak", _bmff_box(b"tkhd", tkhd_payload))
    moov = _bmff_box(b"moov", _bmff_box(b"mvhd", mvhd_payload) + trak)
    mdat = _bmff_box(b"mdat", b"\x00" * 16)
    return ftyp + moov + mdat


def test_ingest_upload_all_modalities_limits_malware_safe_and_idempotency(tmp_path, monkeypatch) -> None:
    _db_file, db_mod, api_main = _bind_isolated_db(
        tmp_path,
        monkeypatch,
        extra_env={"KRSIP_INGEST_MAX_IMAGE_BYTES": "20000"},
    )
    app = api_main.create_app()
    sensor_headers = {"X-Sensor-Key": get_settings().sensor_ingest_key}
    site_id = "vidyasagar-setu-approach-east"

    jpg_bytes = _make_jpeg_bytes()
    png_thermal_bytes = _make_png_bytes()
    wav_bytes = _make_wav_bytes()
    mp4_bytes = _make_mp4_bytes()

    with TestClient(app) as client:
        no_idem = client.post(
            "/api/v1/ingest/upload",
            headers=sensor_headers,
            data={"media_kind": "image", "site_id": site_id, "sensor_id": "CAM-VS-ANPR-01"},
            files={"file": ("frame.jpg", jpg_bytes, "image/jpeg")},
        )
        assert no_idem.status_code == 400

        pe_fake = client.post(
            "/api/v1/ingest/upload",
            headers={**sensor_headers, "Idempotency-Key": "idem-pe-attack-01"},
            data={"media_kind": "image", "site_id": site_id, "sensor_id": "CAM-VS-ANPR-01"},
            files={"file": ("../../payload.exe.jpg", b"MZ\x90\x00" + jpg_bytes, "image/jpeg")},
        )
        assert pe_fake.status_code == 415

        script_fake = client.post(
            "/api/v1/ingest/upload",
            headers={**sensor_headers, "Idempotency-Key": "idem-script-01"},
            data={"media_kind": "audio", "site_id": site_id, "sensor_id": "MIC-VS-01"},
            files={"file": ("clip.wav", b"#!/bin/sh\nrm -rf /\n" + wav_bytes, "audio/wav")},
        )
        assert script_fake.status_code == 415

        corrupt_jpg = client.post(
            "/api/v1/ingest/upload",
            headers={**sensor_headers, "Idempotency-Key": "idem-corrupt-01"},
            data={"media_kind": "image", "site_id": site_id, "sensor_id": "CAM-VS-ANPR-01"},
            files={"file": ("bad.jpg", b"\xff\xd8\xff\xe0not-actually-a-jpeg", "image/jpeg")},
        )
        assert corrupt_jpg.status_code == 415

        oversized = client.post(
            "/api/v1/ingest/upload",
            headers={**sensor_headers, "Idempotency-Key": "idem-oversize-01"},
            data={"media_kind": "image", "site_id": site_id, "sensor_id": "CAM-VS-ANPR-01"},
            files={"file": ("big.jpg", jpg_bytes + (b"\x00" * 25000), "image/jpeg")},
        )
        assert oversized.status_code == 413

        uploads = [
            ("image", "CAM-VS-ANPR-01", "../../etc/passwd;evil.jpg", jpg_bytes, "image/jpeg", "idem-img-01", {"simulate_risk": "high", "plate": "WB-XX-2401"}),
            ("thermal_frame", "CAM-VS-IR-01", "..\\..\\ir_hot.png", png_thermal_bytes, "image/png", "idem-ir-01", {"simulate_risk": "high"}),
            ("video", "CAM-VS-CCTV-01", "clip;drop.mp4", mp4_bytes, "video/mp4", "idem-vid-01", {"simulate_risk": "high"}),
            ("audio", "MIC-VS-01", "engine.wav", wav_bytes, "audio/wav", "idem-aud-01", {"simulate_risk": "low"}),
        ]
        results = {}
        for kind, sensor, fname, raw, mime, ikey, meta in uploads:
            resp = client.post(
                "/api/v1/ingest/upload",
                headers={**sensor_headers, "Idempotency-Key": ikey},
                data={
                    "media_kind": kind,
                    "site_id": site_id,
                    "sensor_id": sensor,
                    "is_synthetic": "true",
                    "metadata_json": json.dumps(meta),
                },
                files={"file": (fname, raw, mime)},
            )
            assert resp.status_code == 202, f"{kind} failed: {resp.text}"
            body = resp.json()
            assert body["status"] == "queued"
            assert body["replayed"] is False
            assert body["is_synthetic"] is True
            results[kind] = body

        done = _drain_worker(app, db_mod, api_main)
        assert done[results["image"]["job_id"]]["persisted"] is True
        assert done[results["thermal_frame"]["job_id"]]["persisted"] is True
        assert done[results["video"]["job_id"]]["persisted"] is True
        assert done[results["audio"]["job_id"]]["persisted"] is False
        assert done[results["audio"]["job_id"]]["modules"] == ["acoustic"]

        with db_mod.SessionLocal() as db:
            ev_rows = db.query(db_mod.EvidenceRecord).all()
            assert len(ev_rows) == 3
            for ev in ev_rows:
                assert "passwd" not in ev.object_key
                assert "evil" not in ev.object_key
                assert "drop" not in ev.object_key

            rows = db.execute(text("SELECT response_json FROM ingest_idempotency")).fetchall()
            for (rj,) in rows:
                assert "WB-XX-2401" not in rj
                assert "WBXX2401" not in rj

            events_before_retry = db.query(db_mod.RiskEventRecord).count()
            signals_before_retry = db.query(db_mod.SignalRecord).count()

        retry_resp = client.post(
            "/api/v1/ingest/upload",
            headers={**sensor_headers, "Idempotency-Key": "idem-img-01"},
            data={
                "media_kind": "image",
                "site_id": site_id,
                "sensor_id": "CAM-VS-ANPR-01",
                "is_synthetic": "true",
                "metadata_json": json.dumps({"simulate_risk": "high", "plate": "WB-XX-2401"}),
            },
            files={"file": ("ignored_different_name.jpg", jpg_bytes, "image/jpeg")},
        )
        assert retry_resp.status_code == 202
        assert retry_resp.json()["replayed"] is True
        assert retry_resp.json()["pass_id"] == results["image"]["pass_id"]
        assert retry_resp.json()["signal_ids"] == done[results["image"]["job_id"]]["signal_ids"]

        with db_mod.SessionLocal() as db:
            assert db.query(db_mod.RiskEventRecord).count() == events_before_retry
            assert db.query(db_mod.SignalRecord).count() == signals_before_retry

        conflict_resp = client.post(
            "/api/v1/ingest/upload",
            headers={**sensor_headers, "Idempotency-Key": "idem-img-01"},
            data={
                "media_kind": "image",
                "site_id": site_id,
                "sensor_id": "CAM-VS-ANPR-01",
                "is_synthetic": "true",
                "metadata_json": json.dumps({"simulate_risk": "low"}),
            },
            files={"file": ("frame.jpg", jpg_bytes, "image/jpeg")},
        )
        assert conflict_resp.status_code == 409


def test_upload_header_bounds_decompression_bomb_and_video_bounds(tmp_path, monkeypatch) -> None:
    _db_file, _db_mod, api_main = _bind_isolated_db(
        tmp_path,
        monkeypatch,
        extra_env={
            "KRSIP_INGEST_MAX_IMAGE_WIDTH": "4096",
            "KRSIP_INGEST_MAX_IMAGE_HEIGHT": "4096",
            "KRSIP_INGEST_MAX_IMAGE_PIXELS": "12000000",
            "KRSIP_INGEST_MAX_VIDEO_WIDTH": "1920",
            "KRSIP_INGEST_MAX_VIDEO_HEIGHT": "1080",
            "KRSIP_INGEST_MAX_VIDEO_DURATION_SECONDS": "30.0",
        },
    )
    app = api_main.create_app()
    sensor_headers = {"X-Sensor-Key": get_settings().sensor_ingest_key}
    site_id = "vidyasagar-setu-approach-east"

    with TestClient(app) as client:
        # 1. Tiny PNG decompression bomb (IHDR claims 10000x10000 pixels, rejected BEFORE decoding)
        bomb_png = _make_fake_png_header_bytes(10000, 10000)
        r_bomb = client.post(
            "/api/v1/ingest/upload",
            headers={**sensor_headers, "Idempotency-Key": "neg-bomb-01"},
            data={"media_kind": "image", "site_id": site_id, "sensor_id": "CAM-1"},
            files={"file": ("bomb.png", bomb_png, "image/png")},
        )
        assert r_bomb.status_code == 422

        # 2. Within max single dimension (4000x4000) but exceeds max_pixels (16M > 12M) -> 422
        pixel_over = _make_fake_png_header_bytes(4000, 4000)
        r_pix = client.post(
            "/api/v1/ingest/upload",
            headers={**sensor_headers, "Idempotency-Key": "neg-pix-01"},
            data={"media_kind": "thermal_frame", "site_id": site_id, "sensor_id": "CAM-IR"},
            files={"file": ("pix.png", pixel_over, "image/png")},
        )
        assert r_pix.status_code == 422

        # 3. Undersized image (8x8 < 16x16) -> 422
        tiny_jpg = _make_jpeg_bytes(width=8, height=8)
        r_tiny = client.post(
            "/api/v1/ingest/upload",
            headers={**sensor_headers, "Idempotency-Key": "neg-tiny-01"},
            data={"media_kind": "image", "site_id": site_id, "sensor_id": "CAM-1"},
            files={"file": ("tiny.jpg", tiny_jpg, "image/jpeg")},
        )
        assert r_tiny.status_code == 422

        # 4. Video exceeding resolution cap (3840x2160 > 1920x1080) -> 422
        vid_4k = _make_mp4_bytes(width=3840, height=2160, duration_seconds=5.0)
        r_v4k = client.post(
            "/api/v1/ingest/upload",
            headers={**sensor_headers, "Idempotency-Key": "neg-vid-res-01"},
            data={"media_kind": "video", "site_id": site_id, "sensor_id": "CAM-V"},
            files={"file": ("4k.mp4", vid_4k, "video/mp4")},
        )
        assert r_v4k.status_code == 422

        # 5. Video exceeding duration cap (120s > 30s) -> 422
        vid_long = _make_mp4_bytes(width=640, height=480, duration_seconds=120.0)
        r_vlong = client.post(
            "/api/v1/ingest/upload",
            headers={**sensor_headers, "Idempotency-Key": "neg-vid-dur-01"},
            data={"media_kind": "video", "site_id": site_id, "sensor_id": "CAM-V"},
            files={"file": ("long.mp4", vid_long, "video/mp4")},
        )
        assert r_vlong.status_code == 422

        # 6. Video missing moov/tkhd header metadata -> 415
        bad_mp4 = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom\x00\x00\x00\x08mdat"
        r_vbad = client.post(
            "/api/v1/ingest/upload",
            headers={**sensor_headers, "Idempotency-Key": "neg-vid-hdr-01"},
            data={"media_kind": "video", "site_id": site_id, "sensor_id": "CAM-V"},
            files={"file": ("bad.mp4", bad_mp4, "video/mp4")},
        )
        assert r_vbad.status_code == 415

        # 7. SVG / HTML / mismatched Content-Type -> 415
        r_svg = client.post(
            "/api/v1/ingest/upload",
            headers={**sensor_headers, "Idempotency-Key": "neg-svg-01"},
            data={"media_kind": "image", "site_id": site_id, "sensor_id": "CAM-1"},
            files={"file": ("x.svg", b"<svg></svg>", "image/svg+xml")},
        )
        assert r_svg.status_code == 415


def test_unflagged_media_memory_only_and_tempfile_cleanup(tmp_path, monkeypatch) -> None:
    _db_file, db_mod, api_main = _bind_isolated_db(tmp_path, monkeypatch)
    app = api_main.create_app()
    sensor_headers = {"X-Sensor-Key": get_settings().sensor_ingest_key}
    site_id = "vidyasagar-setu-approach-east"

    # Override TMPDIR to isolated folder to verify no temp files remain after multipart upload >1MB
    temp_dir = tmp_path / "req_tmp"
    temp_dir.mkdir()
    monkeypatch.setenv("TMP", str(temp_dir))
    monkeypatch.setenv("TEMP", str(temp_dir))

    # >1.2 MB valid WAV upload (crosses Starlette 1MB SpooledTemporaryFile threshold)
    large_wav = _make_wav_bytes(data_size=1_250_000)

    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/ingest/upload",
            headers={**sensor_headers, "Idempotency-Key": "unflagged-mem-01"},
            data={
                "media_kind": "audio",
                "site_id": site_id,
                "sensor_id": "MIC-VS-01",
                "is_synthetic": "true",
                "metadata_json": json.dumps({"simulate_risk": "low"}),
            },
            files={"file": ("big_audio.wav", large_wav, "audio/wav")},
        )
        assert resp.status_code == 202
        assert list(temp_dir.iterdir()) == []
        done = _drain_worker(app, db_mod, api_main)
        assert done[resp.json()["job_id"]]["persisted"] is False

    # Zero objects written to ObjectStorage, zero Evidence rows, and zero leftover temp files
    assert len(app.state.object_storage._objects) == 0
    with db_mod.SessionLocal() as db:
        assert db.query(db_mod.EvidenceRecord).count() == 0
    assert list(temp_dir.iterdir()) == []


def test_replay_tool_realtime_and_accelerated_with_site_and_synthetic_tag(tmp_path, monkeypatch) -> None:
    _db_file, db_mod, api_main = _bind_isolated_db(tmp_path, monkeypatch)
    app = api_main.create_app()
    sensor_key = get_settings().sensor_ingest_key
    site_id = "vidyasagar-setu-approach-east"

    rec_dir = tmp_path / "recordings"
    rec_dir.mkdir()
    (rec_dir / "01_anpr.jpg").write_bytes(_make_jpeg_bytes())
    (rec_dir / "02_thermal.png").write_bytes(_make_png_bytes())
    (rec_dir / "03_clip.mp4").write_bytes(_make_mp4_bytes())
    (rec_dir / "04_sound.wav").write_bytes(_make_wav_bytes())
    (rec_dir / "bad.unknown").write_bytes(b"unknown")

    manifest = rec_dir / "manifest.json"
    manifest.write_text(
        json.dumps(
            [
                {"file": "01_anpr.jpg", "offset_seconds": 0.0, "metadata": {"simulate_risk": "high"}},
                {"file": "02_thermal.png", "media_kind": "thermal_frame", "offset_seconds": 2.0, "metadata": {"simulate_risk": "high"}},
                {"file": "03_clip.mp4", "offset_seconds": 4.0},
                {"file": "04_sound.wav", "offset_seconds": 6.0},
            ]
        ),
        encoding="utf-8",
    )

    items = discover_replay_items(manifest_path=manifest)
    assert len(items) == 4

    with TestClient(app) as client:

        class _TestClientTransport:
            def upload(self, *, headers, data, filename, content, content_type):
                resp = client.post(
                    "/api/v1/ingest/upload",
                    headers=headers,
                    data=data,
                    files={"file": (filename, content, content_type)},
                )
                return resp.status_code, resp.json()

        sleeps_realtime: List[float] = []
        summary_rt = replay_recordings(
            items,
            site_id=site_id,
            sensor_key=sensor_key,
            transport=_TestClientTransport(),
            speed=1.0,
            is_synthetic=True,
            sleep_fn=sleeps_realtime.append,
        )
        assert summary_rt.uploaded == 4
        assert summary_rt.failed == 0
        assert summary_rt.is_synthetic is True
        assert sleeps_realtime == [pytest.approx(2.0), pytest.approx(2.0), pytest.approx(2.0)]

        sleeps_fast: List[float] = []
        summary_fast = replay_recordings(
            items,
            site_id=site_id,
            sensor_key=sensor_key,
            transport=_TestClientTransport(),
            speed=10.0,
            is_synthetic=True,
            sleep_fn=sleeps_fast.append,
        )
        assert summary_fast.replayed_idempotent == 4
        assert summary_fast.failed == 0
        assert sleeps_fast == [pytest.approx(0.2), pytest.approx(0.2), pytest.approx(0.2)]

        _drain_worker(app, db_mod, api_main)
        with db_mod.SessionLocal() as db:
            ev = db.query(db_mod.RiskEventRecord).all()
            assert len(ev) >= 1
            assert all(r.site_id == site_id and r.is_synthetic is True for r in ev)


def test_live_frame_source_interface_webcam_rtsp_and_extensibility(tmp_path, monkeypatch) -> None:
    _db_file, _db_mod, api_main = _bind_isolated_db(tmp_path, monkeypatch)
    app = api_main.create_app()
    sensor_headers = {"X-Sensor-Key": get_settings().sensor_ingest_key}

    class _FakeCapture:
        def __init__(self, target) -> None:
            self.target = target
            self._count = 0

        def isOpened(self) -> bool:
            return True

        def read(self):
            if self._count >= 2:
                return False, None
            self._count += 1
            frame = np.full((64, 96, 3), 80 + self._count * 20, dtype=np.uint8)
            return True, frame

        def release(self) -> None:
            pass

    webcam_src = create_frame_source(
        0,
        site_id="vidyasagar-setu-approach-east",
        sensor_id="CAM-VS-WEBCAM-01",
        capture_factory=_FakeCapture,
    )
    assert isinstance(webcam_src, WebcamFrameSource)

    with webcam_src:
        frames = list(webcam_src.iter_frames())
    assert len(frames) == 2
    assert frames[0].source_label == "webcam:0"
    assert frames[0].frame_bytes.startswith(b"\xff\xd8\xff")
    assert webcam_src._cap is None

    rtsp_src = create_frame_source(
        "rtsp://user:pass@10.0.0.12:554/h264Preview_01_main",
        site_id="vidyasagar-setu-approach-east",
        sensor_id="CAM-VS-RTSP-01",
        capture_factory=_FakeCapture,
    )
    assert isinstance(rtsp_src, RTSPFrameSource)
    assert "user:pass" not in rtsp_src.source_label

    # Negative frame source tests: invalid webcam index, invalid RTSP scheme, failed open
    with pytest.raises(ValueError, match="device_index"):
        WebcamFrameSource(device_index=-1, site_id="s", sensor_id="c")
    with pytest.raises(ValueError, match="Invalid RTSP URL"):
        RTSPFrameSource(rtsp_url="http://not-rtsp/stream", site_id="s", sensor_id="c")

    class _ClosedCap:
        def isOpened(self) -> bool:
            return False

    broken = create_frame_source(0, site_id="s", sensor_id="c", capture_factory=lambda _t: _ClosedCap())
    with pytest.raises(RuntimeError, match="Failed to open video source"):
        broken.open()

    class _CustomThermalSDKSource(FrameSource):
        def __init__(self) -> None:
            self._opened = False

        def open(self) -> None:
            self._opened = True

        def read_frame(self):
            if not self._opened:
                return None
            self._opened = False
            return CapturedFrame(
                site_id="vidyasagar-setu-approach-east",
                sensor_id="CAM-SDK-IR-01",
                media_kind="thermal_frame",
                captured_at=datetime.now(timezone.utc),
                frame_bytes=_make_png_bytes(),
                sequence_num=1,
                source_label="thermal-sdk://mock",
            )

        def close(self) -> None:
            self._opened = False

    with _CustomThermalSDKSource() as custom:
        assert len(list(custom.iter_frames())) == 1

    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/ingest/upload",
            headers={**sensor_headers, "Idempotency-Key": "live-frame-01"},
            data={
                "media_kind": frames[0].media_kind,
                "site_id": frames[0].site_id,
                "sensor_id": frames[0].sensor_id,
                "is_synthetic": "true",
                "metadata_json": json.dumps({"simulate_risk": "high"}),
            },
            files={"file": ("ignored.jpg", frames[0].frame_bytes, "image/jpeg")},
        )
        assert resp.status_code == 202
        done = _drain_worker(app, _db_mod, api_main)
        assert done[resp.json()["job_id"]]["persisted"] is True


def test_device_agent_offline_buffering_and_strict_in_order_upload(tmp_path, monkeypatch) -> None:
    _db_file, db_mod, api_main = _bind_isolated_db(tmp_path, monkeypatch)
    app = api_main.create_app()
    sensor_key = get_settings().sensor_ingest_key
    site_id = "vidyasagar-setu-approach-east"
    spool_db = tmp_path / "edge_agent_spool.sqlite"

    class _FlakyTransport(AgentTransport):
        def __init__(self, client: TestClient) -> None:
            self.client = client
            self.online = False
            self.fail_after_count: int | None = None
            self.delivered_keys: List[str] = []

        def post_signal(self, *, headers, payload):
            if not self.online:
                raise httpx.ConnectError("edge uplink offline")
            if self.fail_after_count is not None and len(self.delivered_keys) >= self.fail_after_count:
                return 503, {"detail": "upstream temporarily unavailable"}
            resp = self.client.post("/api/v1/signals", headers=headers, json=payload)
            if resp.status_code < 300:
                self.delivered_keys.append(headers["Idempotency-Key"])
            return resp.status_code, resp.json()

        def post_upload(self, *, headers, data, content, content_type):
            if not self.online:
                raise httpx.ConnectError("edge uplink offline")
            if self.fail_after_count is not None and len(self.delivered_keys) >= self.fail_after_count:
                return 503, {"detail": "upstream temporarily unavailable"}
            resp = self.client.post(
                "/api/v1/ingest/upload",
                headers=headers,
                data=data,
                files={"file": ("agent.bin", content, content_type)},
            )
            if resp.status_code < 300:
                self.delivered_keys.append(headers["Idempotency-Key"])
            return resp.status_code, resp.json()

    jpg = _make_jpeg_bytes()
    with TestClient(app) as client:
        transport = _FlakyTransport(client)
        agent = DeviceAgentClient(
            site_id=site_id,
            sensor_key=sensor_key,
            spool_path=spool_db,
            transport=transport,
        )

        for i, pass_num in enumerate(["PASS-OFF-01", "PASS-OFF-02", "PASS-OFF-03"], start=1):
            sent, _ = agent.send_or_buffer_upload(
                sensor_id="CAM-VS-ANPR-01",
                media_kind="image",
                content=jpg,
                content_type="image/jpeg",
                pass_id=pass_num,
                is_synthetic=True,
                metadata={"simulate_risk": "high", "seq_tag": i},
                idempotency_key=f"agent-fifo-key-{i}",
            )
            assert sent is False

        assert agent.spool.count_pending() == 3

        transport.online = True
        transport.fail_after_count = 1
        agent_restarted = DeviceAgentClient(
            site_id=site_id,
            sensor_key=sensor_key,
            spool_path=spool_db,
            transport=transport,
        )
        partial_flush = agent_restarted.flush_pending()
        assert partial_flush.succeeded == 1
        assert partial_flush.dead_lettered == 0
        assert partial_flush.stopped_offline is True
        assert partial_flush.remaining_queued == 2
        assert transport.delivered_keys == ["agent-fifo-key-1"]

        agent_restarted.send_or_buffer_upload(
            sensor_id="CAM-VS-ANPR-01",
            media_kind="image",
            content=jpg,
            content_type="image/jpeg",
            pass_id="PASS-OFF-04",
            is_synthetic=True,
            metadata={"simulate_risk": "high", "seq_tag": 4},
            idempotency_key="agent-fifo-key-4",
        )
        assert transport.delivered_keys == ["agent-fifo-key-1"]
        assert agent_restarted.spool.count_pending() == 3

        transport.fail_after_count = None
        final_flush = agent_restarted.flush_pending()
        assert final_flush.succeeded == 3
        assert final_flush.remaining_queued == 0
        assert transport.delivered_keys == [
            "agent-fifo-key-1",
            "agent-fifo-key-2",
            "agent-fifo-key-3",
            "agent-fifo-key-4",
        ]

        _drain_worker(app, db_mod, api_main)
        with db_mod.SessionLocal() as db:
            pass_ids = {r.pass_id for r in db.query(db_mod.RiskEventRecord).all()}
            assert {"PASS-OFF-01", "PASS-OFF-02", "PASS-OFF-03", "PASS-OFF-04"}.issubset(pass_ids)


def test_device_spool_encrypted_at_rest_size_capped_and_retention_pruned(tmp_path) -> None:
    spool_file = tmp_path / "encrypted_spool.sqlite"
    key_b64 = "YWJjZGVmMDEyMzQ1Njc4OWFiY2RlZjAxMjM0NTY3ODk="

    # Missing encryption key must fail closed
    with pytest.raises(RuntimeError, match="KRSIP_DEVICE_SPOOL_KEY"):
        LocalEventSpool(tmp_path / "nokey.sqlite", encryption_key="   ")

    spool = LocalEventSpool(
        spool_file,
        encryption_key=key_b64,
        max_spool_bytes=2048,
        max_spool_events=2,
        retention_seconds=10,
    )

    secret_plate = "WB-XX-SECRET99"
    secret_blob = b"BINARY_JPEG_SECRET_PAYLOAD_12345"
    now = datetime(2026, 12, 9, 12, 0, 0, tzinfo=timezone.utc)

    spool.enqueue(
        kind="upload",
        site_id="site-a",
        sensor_id="cam-1",
        payload={"plate": secret_plate, "note": "sensitive"},
        idempotency_key="enc-k1",
        blob_bytes=secret_blob,
        content_type="image/jpeg",
        now=now,
    )

    # Confirm ZERO plaintext plate or blob bytes in raw sqlite file on disk
    raw_disk_bytes = spool_file.read_bytes()
    assert secret_plate.encode("utf-8") not in raw_disk_bytes
    assert secret_blob not in raw_disk_bytes

    # Byte size cap enforcement
    with pytest.raises(SpoolCapacityError, match="byte cap exceeded"):
        spool.enqueue(
            kind="upload",
            site_id="site-a",
            sensor_id="cam-1",
            payload={"plate": "WB-XX-0002"},
            idempotency_key="enc-oversize",
            blob_bytes=b"X" * 2500,
            now=now + timedelta(seconds=1),
        )

    # Event count cap enforcement (max_spool_events=2)
    spool.enqueue(
        kind="signal",
        site_id="site-a",
        sensor_id="cam-1",
        payload={"plate": "WB-XX-0002"},
        idempotency_key="enc-k2",
        now=now + timedelta(seconds=1),
    )
    with pytest.raises(SpoolCapacityError, match="event cap exceeded"):
        spool.enqueue(
            kind="signal",
            site_id="site-a",
            sensor_id="cam-1",
            payload={"plate": "WB-XX-0003"},
            idempotency_key="enc-k3",
            now=now + timedelta(seconds=2),
        )

    # Retention pruning removes expired rows cleanly
    pruned = spool.prune_expired(now=now + timedelta(seconds=20))
    assert pruned == 2
    assert spool.count_pending() == 0


def test_device_agent_dead_letters_4xx_without_blocking_fifo(tmp_path) -> None:
    spool_file = tmp_path / "dlq_spool.sqlite"
    key_b64 = "YWJjZGVmMDEyMzQ1Njc4OWFiY2RlZjAxMjM0NTY3ODk="

    class _MixedStatusTransport(AgentTransport):
        def __init__(self) -> None:
            self.online = False
            self.delivered: List[str] = []

        def post_signal(self, *, headers, payload):
            if not self.online:
                raise httpx.ConnectError("offline")
            return 201, {"ok": True}

        def post_upload(self, *, headers, data, content, content_type):
            if not self.online:
                raise httpx.ConnectError("offline")
            meta = json.loads(data.get("metadata_json", "{}"))
            if meta.get("force_status") == 415:
                return 415, {"detail": "malware signature rejected"}
            if meta.get("force_status") == 422:
                return 422, {"detail": "dimension bounds exceeded"}
            if meta.get("force_status") == 503 and "retried" not in meta:
                return 503, {"detail": "temporary outage"}
            self.delivered.append(headers["Idempotency-Key"])
            return 201, {"ok": True}

    transport = _MixedStatusTransport()
    agent = DeviceAgentClient(
        site_id="vidyasagar-setu-approach-east",
        sensor_key="k",
        spool_path=spool_file,
        transport=transport,
        encryption_key=key_b64,
    )

    # Immediate 415 -> dead-lettered directly without halting future sends
    transport.online = True
    ok, _ = agent.send_or_buffer_upload(
        sensor_id="CAM-1",
        media_kind="image",
        content=b"MZbad",
        content_type="image/jpeg",
        metadata={"force_status": 415},
        idempotency_key="dlq-immediate-415",
    )
    assert ok is False
    assert agent.spool.count_pending() == 0
    assert agent.spool.count_dead_letters() == 1

    # Offline batch: [good_1, bad_422_2, good_3] -> good_1 sent, bad_422_2 dead-lettered, good_3 sent!
    transport.online = False
    for key, meta in [
        ("fifo-ok-1", {}),
        ("fifo-bad-422-2", {"force_status": 422}),
        ("fifo-ok-3", {}),
    ]:
        agent.send_or_buffer_upload(
            sensor_id="CAM-1",
            media_kind="image",
            content=b"bytes",
            content_type="image/jpeg",
            metadata=meta,
            idempotency_key=key,
        )
    assert agent.spool.count_pending() == 3

    transport.online = True
    report = agent.flush_pending()
    assert report.succeeded == 2
    assert report.dead_lettered == 1
    assert report.stopped_offline is False
    assert report.remaining_queued == 0
    assert transport.delivered == ["fifo-ok-1", "fifo-ok-3"]

    dlq_items = agent.spool.list_dead_letters()
    assert [item.idempotency_key for item in dlq_items] == ["dlq-immediate-415", "fifo-bad-422-2"]
    assert [item.http_status for item in dlq_items] == [415, 422]


def test_idempotency_cache_has_no_plaintext_plates_and_expires_with_retention(tmp_path, monkeypatch) -> None:
    _db_file, db_mod, api_main = _bind_isolated_db(tmp_path, monkeypatch)
    app = api_main.create_app()
    sensor_headers = {"X-Sensor-Key": get_settings().sensor_ingest_key}
    site_id = "vidyasagar-setu-approach-east"
    jpg = _make_jpeg_bytes()

    with TestClient(app) as client:
        r1 = client.post(
            "/api/v1/ingest/upload",
            headers={**sensor_headers, "Idempotency-Key": "idem-ttl-01"},
            data={
                "media_kind": "image",
                "site_id": site_id,
                "sensor_id": "CAM-1",
                "is_synthetic": "true",
                "metadata_json": json.dumps({"simulate_risk": "high", "plate": "WB-XX-7710"}),
            },
            files={"file": ("frame.jpg", jpg, "image/jpeg")},
        )
        assert r1.status_code == 202
        assert r1.json()["replayed"] is False
        _drain_worker(app, db_mod, api_main)

        with db_mod.SessionLocal() as db:
            rec = db.query(db_mod.IngestIdempotencyRecord).one()
            assert "WB-XX-7710" not in rec.response_json
            assert "WBXX7710" not in rec.response_json
            assert rec.expires_at is not None

            # Expire both evidence & idempotency record -> purge deletes both cleanly
            rec.expires_at = datetime.now(timezone.utc) - timedelta(minutes=5)
            for ev in db.query(db_mod.EvidenceRecord).all():
                ev.expires_at = datetime.now(timezone.utc) - timedelta(minutes=5)
            db.commit()

            purge_summary = purge_expired_evidence(db, app.state.object_storage)
            assert purge_summary["purged_count"] >= 1
            assert purge_summary["purged_idempotency_count"] == 1
            assert db.query(db_mod.IngestIdempotencyRecord).count() == 0

        # Same Idempotency-Key after expiration runs fresh (not stale replay)
        r2 = client.post(
            "/api/v1/ingest/upload",
            headers={**sensor_headers, "Idempotency-Key": "idem-ttl-01"},
            data={
                "media_kind": "image",
                "site_id": site_id,
                "sensor_id": "CAM-1",
                "is_synthetic": "true",
                "metadata_json": json.dumps({"simulate_risk": "high", "plate": "WB-XX-7710"}),
            },
            files={"file": ("frame.jpg", jpg, "image/jpeg")},
        )
        assert r2.status_code == 202
        assert r2.json()["replayed"] is False


def test_stub_model_version_tag_and_production_startup_guard(tmp_path, monkeypatch) -> None:
    _db_file, _db_mod, api_main = _bind_isolated_db(tmp_path, monkeypatch)
    app = api_main.create_app()
    sensor_headers = {"X-Sensor-Key": get_settings().sensor_ingest_key}

    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/ingest/upload",
            headers={**sensor_headers, "Idempotency-Key": "stub-tag-01"},
            data={
                "media_kind": "image",
                "site_id": "vidyasagar-setu-approach-east",
                "sensor_id": "CAM-1",
                "is_synthetic": "true",
                "metadata_json": json.dumps({"simulate_risk": "high"}),
            },
            files={"file": ("frame.jpg", _make_jpeg_bytes(), "image/jpeg")},
        )
        assert resp.status_code == 202
        _drain_worker(app, _db_mod, api_main)
        officer_login = client.post(
            "/api/v1/auth/login",
            json={"username": "officer_kol_01", "password": "KrsipOfficer@2026"},
        )
        assert officer_login.status_code == 200
        officer_hdr = {"Authorization": f"Bearer {officer_login.json()['access_token']}"}
        alerts = client.get("/api/v1/alerts", headers=officer_hdr).json()
        ev = alerts[0]
        assert ev["signals"]
        assert all(s["model_version"] == "stub" for s in ev["signals"])
        assert all(s["metadata"]["model_version"] == "stub" for s in ev["signals"])

    # Production startup guard MUST reject stub worker mode (even with oidc_external auth)
    monkeypatch.setenv("KRSIP_ENV", "production")
    monkeypatch.setenv("KRSIP_WORKER_MODE", "stub")
    monkeypatch.setenv("KRSIP_AUTH_MODE", "oidc_external")
    monkeypatch.setenv("KRSIP_ALLOW_DEMO_USERS", "false")
    monkeypatch.setenv("KRSIP_JWT_SECRET", "prod-secret-minimum-32-characters-long-9999")
    monkeypatch.setenv("KRSIP_AUDIT_SIGNING_KEY", "prod-audit-minimum-32-characters-long-9999")
    get_settings.cache_clear()
    with pytest.raises(RuntimeError, match="Stub worker analyzers are prohibited"):
        get_settings()

    # Runtime worker guard also blocks execution even if settings were bypassed
    worker = IngestionWorker()
    with pytest.raises(RuntimeError, match="Stub worker analyzers"):
        worker.analyze(
            WorkerAnalysisJob(
                pass_id="PASS-PROD-BLOCK",
                site_id="vidyasagar-setu-approach-east",
                sensor_id="CAM-1",
                media_kind="image",
                sha256="a" * 64,
                size_bytes=100,
                captured_at=datetime.now(timezone.utc),
            )
        )
    monkeypatch.setenv("KRSIP_ENV", "development")
    get_settings.cache_clear()


def test_per_site_upload_rate_limit_enforced_429(tmp_path, monkeypatch) -> None:
    _db_file, _db_mod, api_main = _bind_isolated_db(
        tmp_path,
        monkeypatch,
        extra_env={
            "KRSIP_INGEST_RATE_LIMIT_PER_SITE": "3",
            "KRSIP_INGEST_RATE_LIMIT_WINDOW_SECONDS": "60",
        },
    )
    app = api_main.create_app()
    sensor_headers = {"X-Sensor-Key": get_settings().sensor_ingest_key}
    jpg = _make_jpeg_bytes()

    with TestClient(app) as client:
        for i in range(3):
            r = client.post(
                "/api/v1/ingest/upload",
                headers={**sensor_headers, "Idempotency-Key": f"rl-key-{i}"},
                data={
                    "media_kind": "image",
                    "site_id": "vidyasagar-setu-approach-east",
                    "sensor_id": "CAM-1",
                },
                files={"file": ("f.jpg", jpg, "image/jpeg")},
            )
            assert r.status_code == 202

        r4 = client.post(
            "/api/v1/ingest/upload",
            headers={**sensor_headers, "Idempotency-Key": "rl-key-blocked"},
            data={
                "media_kind": "image",
                "site_id": "vidyasagar-setu-approach-east",
                "sensor_id": "CAM-1",
            },
            files={"file": ("f.jpg", jpg, "image/jpeg")},
        )
        assert r4.status_code == 429
        assert int(r4.headers["Retry-After"]) >= 1


def test_worker_uses_stubs_only_and_does_not_touch_acoustic_module() -> None:
    worker = IngestionWorker()
    assert "services.vehicle_health.acoustic" not in sys.modules

    for kind in ("image", "video", "thermal_frame", "audio"):
        sigs = worker.analyze(
            WorkerAnalysisJob(
                pass_id=f"PASS-W-{kind}",
                site_id="vidyasagar-setu-approach-east",
                sensor_id="SEN-01",
                media_kind=kind,  # type: ignore[arg-type]
                sha256=hashlib.sha256(kind.encode()).hexdigest(),
                size_bytes=1234,
                captured_at=datetime.now(timezone.utc),
                is_synthetic=True,
            )
        )
        assert len(sigs) >= 1
        assert all(s.model_version == "stub" for s in sigs)
        assert all(s.metadata.get("stub") is True for s in sigs)
