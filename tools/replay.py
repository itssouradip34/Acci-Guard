"""Replay tool for feeding recorded media files into KRSIP at real-time or accelerated speed.

Usage example:
    python -m tools.replay --input-dir ./recordings --site-id vidyasagar-setu-approach-east --speed 10.0 --synthetic
"""

import argparse
import hashlib
import json
import os
import time
import urllib.parse
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence

import httpx

from services.worker.sanitizer import MediaKind


@dataclass(frozen=True)
class ReplayItem:
    file_path: Path
    media_kind: MediaKind
    sensor_id: str
    offset_seconds: float
    pass_id: Optional[str] = None
    metadata: Dict[str, Any] | None = None


@dataclass(frozen=True)
class ReplaySummary:
    site_id: str
    is_synthetic: bool
    speed: float
    total_files: int
    uploaded: int
    replayed_idempotent: int
    failed: int
    elapsed_seconds: float
    responses: List[Dict[str, Any]]


class UploadTransport(Protocol):
    def upload(
        self,
        *,
        headers: Dict[str, str],
        data: Dict[str, str],
        filename: str,
        content: bytes,
        content_type: str,
    ) -> tuple[int, Dict[str, Any]]: ...


class HttpxUploadTransport:
    """HTTP transport for CLI replay against a running KRSIP server."""

    def __init__(self, endpoint_url: str, timeout_seconds: float = 30.0) -> None:
        self.endpoint_url = endpoint_url
        self.timeout_seconds = timeout_seconds

    def upload(
        self,
        *,
        headers: Dict[str, str],
        data: Dict[str, str],
        filename: str,
        content: bytes,
        content_type: str,
    ) -> tuple[int, Dict[str, Any]]:
        with httpx.Client(timeout=self.timeout_seconds) as client:
            resp = client.post(
                self.endpoint_url,
                headers=headers,
                data=data,
                files={"file": (filename, content, content_type)},
            )
        try:
            body = resp.json()
        except Exception:
            body = {"detail": resp.text}
        return resp.status_code, body


_EXT_MEDIA_MAP: Dict[str, tuple[MediaKind, str, str]] = {
    ".jpg": ("image", "image/jpeg", "CAM-VS-ANPR-01"),
    ".jpeg": ("image", "image/jpeg", "CAM-VS-ANPR-01"),
    ".png": ("image", "image/png", "CAM-VS-ANPR-01"),
    ".bmp": ("image", "image/bmp", "CAM-VS-ANPR-01"),
    ".webp": ("image", "image/webp", "CAM-VS-ANPR-01"),
    ".tif": ("thermal_frame", "image/tiff", "CAM-VS-IR-01"),
    ".tiff": ("thermal_frame", "image/tiff", "CAM-VS-IR-01"),
    ".mp4": ("video", "video/mp4", "CAM-VS-CCTV-01"),
    ".avi": ("video", "video/x-msvideo", "CAM-VS-CCTV-01"),
    ".webm": ("video", "video/webm", "CAM-VS-CCTV-01"),
    ".wav": ("audio", "audio/wav", "MIC-VS-AUDIO-01"),
    ".flac": ("audio", "audio/flac", "MIC-VS-AUDIO-01"),
    ".ogg": ("audio", "audio/ogg", "MIC-VS-AUDIO-01"),
    ".mp3": ("audio", "audio/mpeg", "MIC-VS-AUDIO-01"),
}


def infer_media_spec(path: Path) -> tuple[MediaKind, str, str]:
    name_lower = path.name.lower()
    if "thermal" in name_lower and path.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"):
        mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
        return ("thermal_frame", mime, "CAM-VS-IR-01")
    spec = _EXT_MEDIA_MAP.get(path.suffix.lower())
    if spec is None:
        raise ValueError(f"Unsupported recording file extension: {path.name}")
    return spec


def discover_replay_items(
    *,
    input_dir: Optional[Path] = None,
    manifest_path: Optional[Path] = None,
    default_interval_seconds: float = 1.0,
) -> List[ReplayItem]:
    if manifest_path is not None:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        base = manifest_path.parent
        items: List[ReplayItem] = []
        for idx, entry in enumerate(raw):
            fpath = Path(entry["file"])
            if not fpath.is_absolute():
                fpath = base / fpath
            kind, _mime, default_sensor = infer_media_spec(fpath)
            items.append(
                ReplayItem(
                    file_path=fpath,
                    media_kind=entry.get("media_kind", kind),
                    sensor_id=entry.get("sensor_id", default_sensor),
                    offset_seconds=float(entry.get("offset_seconds", idx * default_interval_seconds)),
                    pass_id=entry.get("pass_id"),
                    metadata=entry.get("metadata"),
                )
            )
        return sorted(items, key=lambda x: x.offset_seconds)

    if input_dir is None:
        raise ValueError("Provide either input_dir or manifest_path.")

    files = sorted(
        (p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in _EXT_MEDIA_MAP),
        key=lambda p: p.name,
    )
    return [
        ReplayItem(
            file_path=p,
            media_kind=infer_media_spec(p)[0],
            sensor_id=infer_media_spec(p)[2],
            offset_seconds=float(idx * default_interval_seconds),
        )
        for idx, p in enumerate(files)
    ]


def replay_recordings(
    items: Sequence[ReplayItem],
    *,
    site_id: str,
    sensor_key: str,
    transport: UploadTransport,
    speed: float = 1.0,
    is_synthetic: bool = True,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> ReplaySummary:
    """Replay recorded files in offset order at real-time (speed=1) or accelerated speed."""
    if speed < 0:
        raise ValueError("speed must be >= 0 (use 0 for no delay).")

    start_mono = time.monotonic()
    prev_offset = 0.0
    uploaded = 0
    replayed_idem = 0
    failed = 0
    responses: List[Dict[str, Any]] = []

    for idx, item in enumerate(items):
        delta = max(0.0, item.offset_seconds - prev_offset)
        prev_offset = item.offset_seconds
        if delta > 0 and speed > 0:
            sleep_fn(delta / speed)

        content = item.file_path.read_bytes()
        sha = hashlib.sha256(content).hexdigest()
        pass_id = item.pass_id or f"PASS-RPL-{sha[:8].upper()}-{idx:03d}"
        idem_key = f"replay-{site_id}-{pass_id}-{sha[:16]}"
        _kind, mime, _sensor = infer_media_spec(item.file_path)

        captured_at = datetime.now(timezone.utc).isoformat()
        data = {
            "media_kind": item.media_kind,
            "site_id": site_id,
            "sensor_id": item.sensor_id,
            "pass_id": pass_id,
            "is_synthetic": "true" if is_synthetic else "false",
            "captured_at": captured_at,
            "metadata_json": json.dumps(item.metadata or {"replay_source": "tools.replay"}),
        }
        headers = {
            "X-Sensor-Key": sensor_key,
            "Idempotency-Key": idem_key,
        }
        status_code, body = transport.upload(
            headers=headers,
            data=data,
            filename=item.file_path.name,
            content=content,
            content_type=mime,
        )
        responses.append({"status_code": status_code, "pass_id": pass_id, "body": body})
        if 200 <= status_code < 300:
            if body.get("replayed"):
                replayed_idem += 1
            else:
                uploaded += 1
        else:
            failed += 1

    elapsed = round(time.monotonic() - start_mono, 4)
    return ReplaySummary(
        site_id=site_id,
        is_synthetic=is_synthetic,
        speed=speed,
        total_files=len(items),
        uploaded=uploaded,
        replayed_idempotent=replayed_idem,
        failed=failed,
        elapsed_seconds=elapsed,
        responses=responses,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Replay recorded media files into KRSIP upload pipeline.")
    parser.add_argument("--input-dir", type=Path, default=None, help="Directory of recorded media files.")
    parser.add_argument("--manifest", type=Path, default=None, help="Optional JSON manifest with offsets/metadata.")
    parser.add_argument("--site-id", default="vidyasagar-setu-approach-east")
    parser.add_argument("--sensor-key", default=os.getenv("KRSIP_SENSOR_INGEST_KEY", "dev-sensor-ingest-key-pilot-01"))
    parser.add_argument("--endpoint", default="http://127.0.0.1:8000/api/v1/ingest/upload")
    parser.add_argument("--speed", type=float, default=1.0, help="1.0=realtime, >1.0=accelerated, 0=max speed")
    parser.add_argument("--interval", type=float, default=1.0, help="Seconds between files when no manifest offsets")
    parser.add_argument("--synthetic", dest="synthetic", action="store_true", default=True)
    parser.add_argument("--no-synthetic", dest="synthetic", action="store_false")
    args = parser.parse_args(argv)

    parsed_url = urllib.parse.urlparse(args.endpoint)
    if parsed_url.scheme not in ("http", "https"):
        raise ValueError("Endpoint must use http or https scheme.")

    items = discover_replay_items(
        input_dir=args.input_dir,
        manifest_path=args.manifest,
        default_interval_seconds=args.interval,
    )
    summary = replay_recordings(
        items,
        site_id=args.site_id,
        sensor_key=args.sensor_key,
        transport=HttpxUploadTransport(args.endpoint),
        speed=args.speed,
        is_synthetic=args.synthetic,
    )
    print(
        json.dumps(
            {
                "site_id": summary.site_id,
                "is_synthetic": summary.is_synthetic,
                "speed": summary.speed,
                "total_files": summary.total_files,
                "uploaded": summary.uploaded,
                "replayed_idempotent": summary.replayed_idempotent,
                "failed": summary.failed,
                "elapsed_seconds": summary.elapsed_seconds,
            },
            indent=2,
        )
    )
    return 0 if summary.failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
