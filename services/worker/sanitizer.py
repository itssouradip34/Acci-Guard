"""Malware-safe binary upload validation and header-bound inspection for KRSIP Milestone 2.

Security invariants:
- Never trust, execute, or persist caller filenames; always derive server UUID/SHA256 keys.
- Enforce per-modality byte-size limits before parsing.
- Block executable, script, archive, or polyglot magic headers immediately.
- Read image/thermal-frame width, height, and total pixels strictly from the file header
  BEFORE pixel decoding to neutralize decompression bombs.
- Read video width, height, and duration bounds from container headers (MP4/AVI/WebM).
"""

import hashlib
import json
import os
import struct
import subprocess
import sys
import uuid
from dataclasses import dataclass
from typing import Dict, Literal, Optional, Tuple

from fastapi import HTTPException, status

from services.common.config import AppSettings, get_settings

MediaKind = Literal["image", "video", "audio", "thermal_frame"]

_FORBIDDEN_MAGIC_PREFIXES: Tuple[bytes, ...] = (
    b"MZ",
    b"\x7fELF",
    b"#!",
    b"<?php",
    b"PK\x03\x04",
    b"\xd0\xcf\x11\xe0",
    b"\xfe\xed\xfa\xce",
    b"\xfe\xed\xfa\xcf",
    b"\xcf\xfa\xed\xfe",
    b"\xce\xfa\xed\xfe",
    b"\xca\xfe\xba\xbe",
)

_FORBIDDEN_EMBEDDED_TOKENS: Tuple[bytes, ...] = (
    b"<script",
    b"<SCRIPT",
    b"<?php",
)


@dataclass(frozen=True)
class SanitizedUpload:
    media_kind: MediaKind
    canonical_mime: str
    safe_extension: str
    sha256: str
    size_bytes: int
    raw_bytes: bytes
    width: Optional[int] = None
    height: Optional[int] = None
    duration_seconds: Optional[float] = None

    def safe_object_key(self, site_id: str, pass_id: str) -> str:
        """Generate a server-controlled object key without any caller-supplied filename."""
        clean_site = "".join(c for c in site_id if c.isalnum() or c in "-_") or "site"
        clean_pass = "".join(c for c in pass_id if c.isalnum() or c in "-_") or "pass"
        return (
            f"{clean_site}/{clean_pass}/"
            f"{self.media_kind}_{self.sha256[:12]}_{uuid.uuid4().hex[:8]}.{self.safe_extension}"
        )


def max_bytes_for_kind(media_kind: MediaKind, settings: Optional[AppSettings] = None) -> int:
    cfg = settings or get_settings()
    limits: Dict[MediaKind, int] = {
        "image": cfg.ingest_max_image_bytes,
        "thermal_frame": cfg.ingest_max_thermal_bytes,
        "audio": cfg.ingest_max_audio_bytes,
        "video": cfg.ingest_max_video_bytes,
    }
    return limits[media_kind]


def _sniff_image_format(data: bytes) -> Optional[Tuple[str, str]]:
    if data.startswith(b"\xff\xd8\xff"):
        return ("image/jpeg", "jpg")
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return ("image/png", "png")
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ("image/webp", "webp")
    if data.startswith(b"BM"):
        return ("image/bmp", "bmp")
    if data.startswith(b"II*\x00") or data.startswith(b"MM\x00*"):
        return ("image/tiff", "tiff")
    return None


def _sniff_video_format(data: bytes) -> Optional[Tuple[str, str]]:
    if len(data) >= 12 and data[4:8] == b"ftyp":
        return ("video/mp4", "mp4")
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"AVI ":
        return ("video/x-msvideo", "avi")
    if data.startswith(b"\x1a\x45\xdf\xa3"):
        return ("video/webm", "webm")
    return None


def _sniff_audio_format(data: bytes) -> Optional[Tuple[str, str]]:
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        return ("audio/wav", "wav")
    if data.startswith(b"fLaC"):
        return ("audio/flac", "flac")
    if data.startswith(b"OggS"):
        return ("audio/ogg", "ogg")
    if data.startswith(b"ID3") or (len(data) >= 2 and data[0] == 0xFF and (data[1] & 0xE0) == 0xE0):
        return ("audio/mpeg", "mp3")
    return None


def _validate_declared_mime(media_kind: MediaKind, declared_content_type: Optional[str]) -> None:
    if not declared_content_type:
        return
    ct = declared_content_type.split(";", 1)[0].strip().lower()
    if not ct or ct == "application/octet-stream":
        return
    if ct in {
        "application/x-msdownload",
        "application/x-executable",
        "application/x-sh",
        "application/javascript",
        "text/javascript",
        "text/html",
        "application/x-httpd-php",
        "image/svg+xml",
    }:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Executable/script content type '{ct}' is rejected.",
        )
    expected_prefix = "image/" if media_kind in ("image", "thermal_frame") else f"{media_kind}/"
    if not ct.startswith(expected_prefix):
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Content-Type '{ct}' does not match declared media_kind '{media_kind}'.",
        )


def _parse_png_dimensions(data: bytes) -> Optional[Tuple[int, int]]:
    if len(data) < 24 or data[12:16] != b"IHDR":
        return None
    w, h = struct.unpack(">II", data[16:24])
    return (int(w), int(h)) if (w > 0 and h > 0) else None


def _parse_jpeg_dimensions(data: bytes) -> Optional[Tuple[int, int]]:
    if len(data) < 4 or data[:2] != b"\xff\xd8":
        return None
    pos = 2
    n = len(data)
    sof_markers = {
        0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7,
        0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF,
    }
    while pos + 4 <= n:
        if data[pos] != 0xFF:
            return None
        while pos < n and data[pos] == 0xFF:
            pos += 1
        if pos >= n:
            return None
        marker = data[pos]
        pos += 1
        if marker in (0xD8, 0xD9) or (0xD0 <= marker <= 0xD7) or marker == 0x01:
            continue
        if pos + 2 > n:
            return None
        seg_len = struct.unpack(">H", data[pos : pos + 2])[0]
        if seg_len < 2 or pos + seg_len > n:
            return None
        if marker in sof_markers:
            if pos + 7 > n:
                return None
            h, w = struct.unpack(">HH", data[pos + 3 : pos + 7])
            return (int(w), int(h)) if (w > 0 and h > 0) else None
        pos += seg_len
    return None


def _parse_bmp_dimensions(data: bytes) -> Optional[Tuple[int, int]]:
    if len(data) < 26 or data[:2] != b"BM":
        return None
    w, h = struct.unpack("<ii", data[18:26])
    return (int(w), abs(int(h))) if (w > 0 and h != 0) else None


def _parse_webp_dimensions(data: bytes) -> Optional[Tuple[int, int]]:
    if len(data) < 30 or data[:4] != b"RIFF" or data[8:12] != b"WEBP":
        return None
    chunk = data[12:16]
    if chunk == b"VP8X" and len(data) >= 30:
        w = 1 + int.from_bytes(data[24:27], "little")
        h = 1 + int.from_bytes(data[27:30], "little")
        return w, h
    if chunk == b"VP8L" and len(data) >= 25:
        bits = int.from_bytes(data[21:25], "little")
        w = 1 + (bits & 0x3FFF)
        h = 1 + ((bits >> 14) & 0x3FFF)
        return w, h
    if chunk == b"VP8 " and len(data) >= 30:
        w = int.from_bytes(data[26:28], "little") & 0x3FFF
        h = int.from_bytes(data[28:30], "little") & 0x3FFF
        return (w, h) if (w > 0 and h > 0) else None
    return None


def _parse_tiff_dimensions(data: bytes) -> Optional[Tuple[int, int]]:
    if len(data) < 8:
        return None
    if data[:4] == b"II*\x00":
        endian = "<"
    elif data[:4] == b"MM\x00*":
        endian = ">"
    else:
        return None
    ifd_offset = struct.unpack(endian + "I", data[4:8])[0]
    if ifd_offset + 2 > len(data):
        return None
    num_entries = struct.unpack(endian + "H", data[ifd_offset : ifd_offset + 2])[0]
    width: Optional[int] = None
    height: Optional[int] = None
    pos = ifd_offset + 2
    for _ in range(min(num_entries, 128)):
        if pos + 12 > len(data):
            break
        tag, field_type, count = struct.unpack(endian + "HHI", data[pos : pos + 8])
        val_bytes = data[pos + 8 : pos + 12]
        if tag in (256, 257) and count >= 1:
            if field_type == 3:  # SHORT
                val = struct.unpack(endian + "H", val_bytes[:2])[0]
            elif field_type == 4:  # LONG
                val = struct.unpack(endian + "I", val_bytes)[0]
            else:
                val = 0
            if tag == 256:
                width = val
            else:
                height = val
        pos += 12
    if width and height:
        return int(width), int(height)
    return None


def _read_image_header_dimensions(raw_bytes: bytes, ext: str, cfg: AppSettings) -> Tuple[int, int]:
    """Read width/height purely from binary image header BEFORE decoding pixels."""
    dims: Optional[Tuple[int, int]] = None
    if ext == "png":
        dims = _parse_png_dimensions(raw_bytes)
    elif ext == "jpg":
        dims = _parse_jpeg_dimensions(raw_bytes)
    elif ext == "bmp":
        dims = _parse_bmp_dimensions(raw_bytes)
    elif ext == "webp":
        dims = _parse_webp_dimensions(raw_bytes)
    elif ext == "tiff":
        dims = _parse_tiff_dimensions(raw_bytes)

    if dims is None:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unable to parse valid '{ext}' image header dimensions.",
        )

    width, height = dims
    if width < cfg.ingest_min_image_width or height < cfg.ingest_min_image_height:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Image dimensions {width}x{height} below minimum {cfg.ingest_min_image_width}x{cfg.ingest_min_image_height}.",
        )
    if width > cfg.ingest_max_image_width or height > cfg.ingest_max_image_height:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Image dimensions {width}x{height} exceed maximum {cfg.ingest_max_image_width}x{cfg.ingest_max_image_height}.",
        )
    if (width * height) > cfg.ingest_max_image_pixels:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Image pixel count {width * height} exceeds maximum {cfg.ingest_max_image_pixels}.",
        )
    return width, height


def _iter_bmff_boxes(data: bytes, start: int, end: int):
    pos = start
    while pos + 8 <= end:
        size = struct.unpack(">I", data[pos : pos + 4])[0]
        box_type = data[pos + 4 : pos + 8]
        header_len = 8
        if size == 1:
            if pos + 16 > end:
                break
            size = struct.unpack(">Q", data[pos + 8 : pos + 16])[0]
            header_len = 16
        elif size == 0:
            size = end - pos
        if size < header_len or pos + size > end:
            break
        yield box_type, pos + header_len, pos + size
        pos += size


def _parse_mp4_header(data: bytes) -> Optional[Tuple[int, int, float]]:
    duration_sec: Optional[float] = None
    width: int = 0
    height: int = 0

    for btype, bstart, bend in _iter_bmff_boxes(data, 0, len(data)):
        if btype == b"moov":
            for mtype, mstart, mend in _iter_bmff_boxes(data, bstart, bend):
                if mtype == b"mvhd" and mstart + 20 <= mend:
                    ver = data[mstart]
                    if ver == 0 and mstart + 20 <= mend:
                        timescale, duration = struct.unpack(">II", data[mstart + 12 : mstart + 20])
                        if timescale > 0:
                            duration_sec = duration / float(timescale)
                    elif ver == 1 and mstart + 32 <= mend:
                        timescale = struct.unpack(">I", data[mstart + 20 : mstart + 24])[0]
                        duration = struct.unpack(">Q", data[mstart + 24 : mstart + 32])[0]
                        if timescale > 0:
                            duration_sec = duration / float(timescale)
                elif mtype == b"trak":
                    for ttype, tstart, tend in _iter_bmff_boxes(data, mstart, mend):
                        if ttype == b"tkhd" and tstart + 84 <= tend:
                            ver = data[tstart]
                            if ver == 0 and tstart + 84 <= tend:
                                w_fp, h_fp = struct.unpack(">II", data[tstart + 76 : tstart + 84])
                                if w_fp > 0 and h_fp > 0:
                                    width, height = w_fp >> 16, h_fp >> 16
                            elif ver == 1 and tstart + 96 <= tend:
                                w_fp, h_fp = struct.unpack(">II", data[tstart + 88 : tstart + 96])
                                if w_fp > 0 and h_fp > 0:
                                    width, height = w_fp >> 16, h_fp >> 16
    if duration_sec is None or width <= 0 or height <= 0:
        return None
    return width, height, duration_sec


def _parse_avi_header(data: bytes) -> Optional[Tuple[int, int, float]]:
    idx = data.find(b"avih", 0, min(len(data), 4096))
    if idx == -1 or idx + 8 + 40 > len(data):
        return None
    payload = data[idx + 8 : idx + 8 + 40]
    us_per_frame = struct.unpack("<I", payload[0:4])[0]
    total_frames = struct.unpack("<I", payload[16:20])[0]
    width = struct.unpack("<I", payload[32:36])[0]
    height = struct.unpack("<I", payload[36:40])[0]
    if us_per_frame == 0 or total_frames == 0 or width == 0 or height == 0:
        return None
    duration_sec = (us_per_frame * total_frames) / 1_000_000.0
    return int(width), int(height), float(duration_sec)


def _read_ebml_vint(data: bytes, pos: int, *, mask_first_bit: bool = True) -> Optional[Tuple[int, int]]:
    if pos >= len(data):
        return None
    first = data[pos]
    if first == 0:
        return None
    length = 1
    mask = 0x80
    while length <= 8 and not (first & mask):
        mask >>= 1
        length += 1
    if length > 8 or pos + length > len(data):
        return None
    val = first & (mask - 1) if mask_first_bit else first
    for i in range(1, length):
        val = (val << 8) | data[pos + i]
    return val, pos + length


def _parse_webm_header(data: bytes) -> Optional[Tuple[int, int, float]]:
    # Lightweight scan inside Segment for TimecodeScale (0x2AD7B1), Duration (0x4489),
    # PixelWidth (0xB0), PixelHeight (0xBA).
    timecode_scale = 1_000_000
    duration_raw: Optional[float] = None
    width: int = 0
    height: int = 0

    def _walk(start: int, end: int, depth: int) -> None:
        nonlocal timecode_scale, duration_raw, width, height
        if depth > 6:
            return
        pos = start
        while pos < end:
            id_res = _read_ebml_vint(data, pos, mask_first_bit=False)
            if id_res is None:
                break
            eid, pos_after_id = id_res
            sz_res = _read_ebml_vint(data, pos_after_id, mask_first_bit=True)
            if sz_res is None:
                break
            esize, payload_start = sz_res
            payload_end = min(end, payload_start + esize)
            # Container elements
            if eid in (0x18538067, 0x1549A966, 0x1654AE6B, 0xAE, 0xE0):
                _walk(payload_start, payload_end, depth + 1)
            elif eid == 0x2AD7B1 and 1 <= esize <= 8:
                timecode_scale = int.from_bytes(data[payload_start:payload_end], "big")
            elif eid == 0x4489:
                if esize == 4:
                    duration_raw = struct.unpack(">f", data[payload_start:payload_end])[0]
                elif esize == 8:
                    duration_raw = struct.unpack(">d", data[payload_start:payload_end])[0]
            elif eid == 0xB0 and 1 <= esize <= 4:
                width = int.from_bytes(data[payload_start:payload_end], "big")
            elif eid == 0xBA and 1 <= esize <= 4:
                height = int.from_bytes(data[payload_start:payload_end], "big")
            pos = payload_start + esize

    _walk(0, len(data), 0)
    if duration_raw is None or width <= 0 or height <= 0:
        return None
    duration_sec = (duration_raw * timecode_scale) / 1_000_000_000.0
    return width, height, duration_sec


def _read_video_header_bounds(raw_bytes: bytes, ext: str, cfg: AppSettings) -> Tuple[int, int, float]:
    parsed: Optional[Tuple[int, int, float]] = None
    if ext == "mp4":
        parsed = _parse_mp4_header(raw_bytes)
    elif ext == "avi":
        parsed = _parse_avi_header(raw_bytes)
    elif ext == "webm":
        parsed = _parse_webm_header(raw_bytes)

    if parsed is None:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Video container '{ext}' lacks readable header resolution/duration metadata.",
        )
    width, height, duration_sec = parsed
    if width < cfg.ingest_min_video_width or height < cfg.ingest_min_video_height:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Video resolution {width}x{height} below minimum {cfg.ingest_min_video_width}x{cfg.ingest_min_video_height}.",
        )
    if width > cfg.ingest_max_video_width or height > cfg.ingest_max_video_height:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Video resolution {width}x{height} exceeds maximum {cfg.ingest_max_video_width}x{cfg.ingest_max_video_height}.",
        )
    if duration_sec < cfg.ingest_min_video_duration_seconds:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Video duration {duration_sec:.2f}s below minimum {cfg.ingest_min_video_duration_seconds:.2f}s.",
        )
    if duration_sec > cfg.ingest_max_video_duration_seconds:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Video duration {duration_sec:.2f}s exceeds maximum {cfg.ingest_max_video_duration_seconds:.2f}s.",
        )
    return width, height, round(duration_sec, 4)


def _verify_image_pixels_in_memory(
    raw_bytes: bytes,
    safe_ext: str,
    cfg: Optional[AppSettings] = None,
) -> None:
    """Decode untrusted image bytes inside an isolated subprocess with time and memory limits."""
    settings = cfg or get_settings()
    if safe_ext not in ("jpg", "png", "bmp", "webp", "tiff"):
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported image codec '{safe_ext}'.",
        )
    timeout_s = max(0.2, float(settings.ingest_decode_timeout_seconds))
    mem_mb = max(32, int(settings.ingest_decode_memory_mb))
    max_pixels = int(settings.ingest_max_image_pixels)
    try:
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "services.worker._media_decode_worker",
                safe_ext,
                str(mem_mb),
                str(max_pixels),
            ],
            input=raw_bytes,
            capture_output=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Untrusted media decode exceeded subprocess timeout ({timeout_s:.1f}s).",
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Subprocess media decode failed: {exc}",
        ) from exc

    if proc.returncode != 0:
        err_detail = proc.stderr.decode("utf-8", errors="replace").strip() or f"exit_code={proc.returncode}"
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Image payload failed isolated decode ({err_detail[:220]}).",
        )
    try:
        meta = json.loads(proc.stdout.decode("utf-8"))
        if int(meta["width"]) * int(meta["height"]) > max_pixels:
            raise ValueError("Decoded pixel budget exceeded.")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Invalid decoder worker output: {exc}",
        ) from exc


def inspect_and_sanitize_upload(
    *,
    media_kind: MediaKind,
    raw_bytes: bytes,
    declared_content_type: Optional[str] = None,
    settings: Optional[AppSettings] = None,
) -> SanitizedUpload:
    """Validate upload size, magic bytes, header bounds, and decode integrity in memory.

    Caller filenames are excluded completely so they never touch disk, logs, or storage keys.
    """
    cfg = settings or get_settings()
    if not raw_bytes:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded file is empty.")

    limit = max_bytes_for_kind(media_kind, settings=cfg)
    if len(raw_bytes) > limit:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"Upload exceeds maximum allowed size for '{media_kind}' ({limit} bytes).",
        )

    _validate_declared_mime(media_kind, declared_content_type)

    head = raw_bytes[:1024]
    stripped_head = head.lstrip()
    for sig in _FORBIDDEN_MAGIC_PREFIXES:
        if raw_bytes.startswith(sig) or stripped_head.startswith(sig):
            raise HTTPException(
                status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                detail="Uploaded payload matches a blocked executable or script signature.",
            )
    for tok in _FORBIDDEN_EMBEDDED_TOKENS:
        if tok in head:
            raise HTTPException(
                status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                detail="Uploaded payload contains disallowed active script content.",
            )

    width: Optional[int] = None
    height: Optional[int] = None
    duration_seconds: Optional[float] = None

    if media_kind == "image":
        sniffed = _sniff_image_format(raw_bytes)
        if sniffed is None or sniffed[1] == "tiff":
            raise HTTPException(
                status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                detail="Invalid image magic bytes; expected JPEG, PNG, WEBP, or BMP.",
            )
        canonical_mime, safe_ext = sniffed
        # Header-only dimension/pixel check BEFORE decoding pixels
        width, height = _read_image_header_dimensions(raw_bytes, safe_ext, cfg)
        _verify_image_pixels_in_memory(raw_bytes, safe_ext, cfg)
    elif media_kind == "thermal_frame":
        sniffed = _sniff_image_format(raw_bytes)
        if sniffed is None or sniffed[1] == "webp":
            raise HTTPException(
                status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                detail="Invalid thermal frame magic bytes; expected PNG, JPEG, TIFF, or BMP.",
            )
        canonical_mime, safe_ext = sniffed
        # Header-only dimension/pixel check BEFORE decoding pixels
        width, height = _read_image_header_dimensions(raw_bytes, safe_ext, cfg)
        _verify_image_pixels_in_memory(raw_bytes, safe_ext, cfg)
    elif media_kind == "video":
        sniffed = _sniff_video_format(raw_bytes)
        if sniffed is None:
            raise HTTPException(
                status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                detail="Invalid video magic bytes; expected MP4, AVI, or WebM.",
            )
        canonical_mime, safe_ext = sniffed
        width, height, duration_seconds = _read_video_header_bounds(raw_bytes, safe_ext, cfg)
    elif media_kind == "audio":
        sniffed = _sniff_audio_format(raw_bytes)
        if sniffed is None:
            raise HTTPException(
                status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                detail="Invalid audio magic bytes; expected WAV, FLAC, OGG, or MP3.",
            )
        canonical_mime, safe_ext = sniffed
    else:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Unsupported media_kind '{media_kind}'.",
        )

    digest = hashlib.sha256(raw_bytes).hexdigest()
    return SanitizedUpload(
        media_kind=media_kind,
        canonical_mime=canonical_mime,
        safe_extension=safe_ext,
        sha256=digest,
        size_bytes=len(raw_bytes),
        raw_bytes=raw_bytes,
        width=width,
        height=height,
        duration_seconds=duration_seconds,
    )
