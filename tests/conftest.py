"""Pytest defaults ensuring isolated Milestone 1 crypto and storage settings."""

import os

os.environ.setdefault("KRSIP_SEED_DEMO", "false")
os.environ.setdefault("KRSIP_OBJECT_STORAGE", "memory")
os.environ.setdefault("KRSIP_PASS_STAGING", "memory")
os.environ.setdefault(
    "KRSIP_PLATE_ENCRYPTION_KEY",
    "MDEyMzQ1Njc4OWFiY2RlZjAxMjM0NTY3ODlhYmNkZWY=",
)
os.environ.setdefault("KRSIP_PLATE_ENCRYPTION_KEY_ID", "krsip-plate-enc-test-v1")
os.environ.setdefault(
    "KRSIP_PLATE_HMAC_KEY",
    "ZmVkY2JhOTg3NjU0MzIxMGZlZGNiYTk4NzY1NDMyMTA=",
)
os.environ.setdefault("KRSIP_PLATE_HMAC_KEY_ID", "krsip-plate-hmac-test-v1")
os.environ.setdefault(
    "KRSIP_DEVICE_SPOOL_KEY",
    "YWJjZGVmMDEyMzQ1Njc4OWFiY2RlZjAxMjM0NTY3ODk=",
)
