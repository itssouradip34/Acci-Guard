"""Live stream frame readers behind an extensible FrameSource interface.

Supports:
- Local webcams via integer device index (WebcamFrameSource)
- RTSP / RTSPS camera streams (RTSPFrameSource)
- Future custom sources (MJPEG, thermal SDK, folder watchers) via FrameSource ABC.
"""

import time
import urllib.parse
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Iterator, Optional

import cv2
import numpy as np

from .sanitizer import MediaKind


@dataclass(frozen=True)
class CapturedFrame:
    site_id: str
    sensor_id: str
    media_kind: MediaKind
    captured_at: datetime
    frame_bytes: bytes
    sequence_num: int
    source_label: str
    metadata: Dict[str, Any] = field(default_factory=dict)


class FrameSource(ABC):
    """Abstract live frame reader interface so new camera/sensor sources plug in cleanly."""

    @abstractmethod
    def open(self) -> None:
        """Open connection to the underlying stream/device."""

    @abstractmethod
    def read_frame(self) -> Optional[CapturedFrame]:
        """Read the next encoded frame, or None on end-of-stream / transient skip."""

    @abstractmethod
    def close(self) -> None:
        """Release underlying capture handles cleanly."""

    def __enter__(self) -> "FrameSource":
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def iter_frames(self, max_frames: Optional[int] = None) -> Iterator[CapturedFrame]:
        yielded = 0
        while max_frames is None or yielded < max_frames:
            frame = self.read_frame()
            if frame is None:
                break
            yielded += 1
            yield frame


class OpenCVStreamSource(FrameSource):
    """FrameSource backed by cv2.VideoCapture for local webcams or RTSP streams."""

    def __init__(
        self,
        *,
        target: int | str,
        site_id: str,
        sensor_id: str,
        media_kind: MediaKind = "image",
        sample_interval_seconds: float = 0.0,
        jpeg_quality: int = 85,
        max_consecutive_failures: int = 3,
        capture_factory: Optional[Callable[[int | str], Any]] = None,
        source_label: Optional[str] = None,
    ) -> None:
        self.target = target
        self.site_id = site_id
        self.sensor_id = sensor_id
        self.media_kind: MediaKind = media_kind
        self.sample_interval_seconds = max(0.0, float(sample_interval_seconds))
        self.jpeg_quality = int(jpeg_quality)
        self.max_consecutive_failures = max(1, int(max_consecutive_failures))
        self._capture_factory = capture_factory or cv2.VideoCapture
        self.source_label = source_label or str(target)
        self._cap: Any = None
        self._seq: int = 0
        self._last_emit_mono: float = 0.0

    def open(self) -> None:
        if self._cap is not None:
            return
        cap = self._capture_factory(self.target)
        if cap is None or not cap.isOpened():
            raise RuntimeError(f"Failed to open video source '{self.source_label}'.")
        self._cap = cap

    def read_frame(self) -> Optional[CapturedFrame]:
        if self._cap is None:
            self.open()

        failures = 0
        while failures < self.max_consecutive_failures:
            ok, bgr = self._cap.read()
            if ok and bgr is not None and isinstance(bgr, np.ndarray) and bgr.size > 0:
                if self.sample_interval_seconds > 0 and self._last_emit_mono > 0:
                    elapsed = time.monotonic() - self._last_emit_mono
                    if elapsed < self.sample_interval_seconds:
                        time.sleep(self.sample_interval_seconds - elapsed)

                enc_ok, buf = cv2.imencode(
                    ".jpg",
                    bgr,
                    [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality],
                )
                if not enc_ok:
                    raise RuntimeError("Failed to JPEG-encode captured frame.")

                self._seq += 1
                self._last_emit_mono = time.monotonic()
                return CapturedFrame(
                    site_id=self.site_id,
                    sensor_id=self.sensor_id,
                    media_kind=self.media_kind,
                    captured_at=datetime.now(timezone.utc),
                    frame_bytes=buf.tobytes(),
                    sequence_num=self._seq,
                    source_label=self.source_label,
                    metadata={"width": int(bgr.shape[1]), "height": int(bgr.shape[0])},
                )
            failures += 1
        return None

    def close(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            finally:
                self._cap = None


class WebcamFrameSource(OpenCVStreamSource):
    """Live local webcam reader (integer USB/laptop camera index)."""

    def __init__(
        self,
        *,
        device_index: int = 0,
        site_id: str,
        sensor_id: str,
        media_kind: MediaKind = "image",
        sample_interval_seconds: float = 0.0,
        capture_factory: Optional[Callable[[int | str], Any]] = None,
    ) -> None:
        if device_index < 0:
            raise ValueError("device_index must be >= 0")
        super().__init__(
            target=device_index,
            site_id=site_id,
            sensor_id=sensor_id,
            media_kind=media_kind,
            sample_interval_seconds=sample_interval_seconds,
            capture_factory=capture_factory,
            source_label=f"webcam:{device_index}",
        )


class RTSPFrameSource(OpenCVStreamSource):
    """Live RTSP / RTSPS IP camera reader."""

    def __init__(
        self,
        *,
        rtsp_url: str,
        site_id: str,
        sensor_id: str,
        media_kind: MediaKind = "image",
        sample_interval_seconds: float = 0.0,
        capture_factory: Optional[Callable[[int | str], Any]] = None,
    ) -> None:
        parsed = urllib.parse.urlparse(rtsp_url)
        if parsed.scheme.lower() not in ("rtsp", "rtsps") or not parsed.netloc:
            raise ValueError(f"Invalid RTSP URL: '{rtsp_url}'")
        safe_label = f"{parsed.scheme}://{parsed.hostname or 'camera'}"
        super().__init__(
            target=rtsp_url,
            site_id=site_id,
            sensor_id=sensor_id,
            media_kind=media_kind,
            sample_interval_seconds=sample_interval_seconds,
            capture_factory=capture_factory,
            source_label=safe_label,
        )


def create_frame_source(
    source: int | str,
    *,
    site_id: str,
    sensor_id: str,
    media_kind: MediaKind = "image",
    sample_interval_seconds: float = 0.0,
    capture_factory: Optional[Callable[[int | str], Any]] = None,
) -> FrameSource:
    """Construct appropriate FrameSource for webcam index or RTSP URL."""
    if isinstance(source, int) or (isinstance(source, str) and source.isdigit()):
        return WebcamFrameSource(
            device_index=int(source),
            site_id=site_id,
            sensor_id=sensor_id,
            media_kind=media_kind,
            sample_interval_seconds=sample_interval_seconds,
            capture_factory=capture_factory,
        )
    return RTSPFrameSource(
        rtsp_url=str(source),
        site_id=site_id,
        sensor_id=sensor_id,
        media_kind=media_kind,
        sample_interval_seconds=sample_interval_seconds,
        capture_factory=capture_factory,
    )
