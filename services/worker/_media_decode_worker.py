"""Isolated subprocess media pixel-decoding verifier with OS memory/CPU bounds.

Invoked as:
    python -m services.worker._media_decode_worker <safe_ext> <memory_mb> <max_pixels>

Reads raw media bytes from stdin, enforces OS-level memory/CPU caps (RLIMIT_AS/RLIMIT_CPU
on POSIX; Windows Job Object ProcessMemoryLimit + Pillow MAX_IMAGE_PIXELS on Windows),
decodes pixels cleanly without loading OpenCV/PyTorch, and writes JSON dimensions on stdout.
"""

import io
import json
import os
import sys

from PIL import (
    BmpImagePlugin,
    Image,
    JpegImagePlugin,
    PngImagePlugin,
    TiffImagePlugin,
    WebPImagePlugin,
)

_PLUGIN_MAP = {
    "jpg": JpegImagePlugin.JpegImageFile,
    "png": PngImagePlugin.PngImageFile,
    "bmp": BmpImagePlugin.BmpImageFile,
    "webp": WebPImagePlugin.WebPImageFile,
    "tiff": TiffImagePlugin.TiffImageFile,
}


def _apply_memory_limit(memory_mb: int) -> None:
    if memory_mb <= 0:
        return
    limit_bytes = int(memory_mb) * 1024 * 1024
    if os.name == "posix":
        import resource

        try:
            resource.setrlimit(resource.RLIMIT_AS, (limit_bytes, limit_bytes))
        except (ValueError, resource.error):
            pass
        try:
            resource.setrlimit(resource.RLIMIT_CPU, (10, 10))
        except (ValueError, resource.error):
            pass
    elif os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            kernel32 = ctypes.windll.kernel32

            class IO_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("ReadOperationCount", ctypes.c_uint64),
                    ("WriteOperationCount", ctypes.c_uint64),
                    ("OtherOperationCount", ctypes.c_uint64),
                    ("ReadTransferCount", ctypes.c_uint64),
                    ("WriteTransferCount", ctypes.c_uint64),
                    ("OtherTransferCount", ctypes.c_uint64),
                ]

            class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
                _fields_ = [
                    ("PerProcessUserTimeLimit", ctypes.c_int64),
                    ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD),
                    ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t),
                    ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t),
                    ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD),
                ]

            class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
                _fields_ = [
                    ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
                    ("IoInfo", IO_COUNTERS),
                    ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t),
                ]

            JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x00000100
            JobObjectExtendedLimitInformation = 9

            job = kernel32.CreateJobObjectW(None, None)
            if job:
                info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
                info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_PROCESS_MEMORY
                info.ProcessMemoryLimit = limit_bytes
                kernel32.SetInformationJobObject(
                    job,
                    JobObjectExtendedLimitInformation,
                    ctypes.byref(info),
                    ctypes.sizeof(info),
                )
                kernel32.AssignProcessToJobObject(job, kernel32.GetCurrentProcess())
        except Exception:
            pass


def main() -> int:
    if len(sys.argv) < 4:
        sys.stderr.write("Usage: _media_decode_worker <safe_ext> <memory_mb> <max_pixels>\n")
        return 2

    safe_ext = sys.argv[1].strip().lower()
    memory_mb = int(sys.argv[2])
    max_pixels = int(sys.argv[3])

    _apply_memory_limit(memory_mb)
    if max_pixels > 0:
        Image.MAX_IMAGE_PIXELS = max_pixels

    cls = _PLUGIN_MAP.get(safe_ext)
    if cls is None:
        sys.stderr.write(f"Unsupported image codec '{safe_ext}'.\n")
        return 3

    raw_bytes = sys.stdin.buffer.read()
    try:
        with cls(io.BytesIO(raw_bytes)) as img:
            w, h = img.size
            if max_pixels > 0 and (w * h) > max_pixels:
                raise ValueError(f"Decoded pixel count {w * h} exceeds limit {max_pixels}")
            img.load()
        sys.stdout.write(json.dumps({"width": int(w), "height": int(h)}))
        return 0
    except BaseException as exc:
        sys.stderr.write(f"{type(exc).__name__}: {exc}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
