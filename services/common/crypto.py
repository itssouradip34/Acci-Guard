"""Cryptographic helpers for KRSIP Milestone 1.

Enforces separate keys for plate encryption (AES-256-GCM) and plate blind-index
HMAC-SHA256, each tagged with an explicit key_id. Also provides per-site hashed
sensor API key derivation and verification.
"""

import base64
import hashlib
import hmac
import os
from dataclasses import dataclass
from typing import Iterable, Optional

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from services.common.config import decode_key_bytes, get_settings


@dataclass(frozen=True)
class EncryptedPlate:
    ciphertext_b64: str
    nonce_b64: str
    key_id: str
    hmac_hex: str
    hmac_key_id: str


def _normalize_for_crypto(plate: str) -> str:
    cleaned = "".join(ch for ch in plate.upper() if ch.isalnum())
    return cleaned or "UNREADABLE"


def compute_plate_hmac(
    plate: str,
    *,
    hmac_key: Optional[str] = None,
    hmac_key_id: Optional[str] = None,
) -> tuple[str, str]:
    settings = get_settings()
    key_bytes = decode_key_bytes(hmac_key or settings.plate_hmac_key, min_bytes=32)
    kid = hmac_key_id or settings.plate_hmac_key_id
    norm = _normalize_for_crypto(plate)
    digest = hmac.new(key_bytes, norm.encode("utf-8"), hashlib.sha256).hexdigest()
    return digest, kid


def encrypt_plate(
    plate: str,
    *,
    enc_key: Optional[str] = None,
    enc_key_id: Optional[str] = None,
    hmac_key: Optional[str] = None,
    hmac_key_id: Optional[str] = None,
) -> EncryptedPlate:
    settings = get_settings()
    aes_key = decode_key_bytes(enc_key or settings.plate_encryption_key, min_bytes=32)[:32]
    kid = enc_key_id or settings.plate_encryption_key_id
    nonce = os.urandom(12)
    aesgcm = AESGCM(aes_key)
    ct = aesgcm.encrypt(nonce, plate.encode("utf-8"), kid.encode("utf-8"))
    hmac_hex, h_kid = compute_plate_hmac(plate, hmac_key=hmac_key, hmac_key_id=hmac_key_id)
    return EncryptedPlate(
        ciphertext_b64=base64.b64encode(ct).decode("ascii"),
        nonce_b64=base64.b64encode(nonce).decode("ascii"),
        key_id=kid,
        hmac_hex=hmac_hex,
        hmac_key_id=h_kid,
    )


def decrypt_plate(
    ciphertext_b64: str,
    nonce_b64: str,
    key_id: str,
    *,
    enc_key: Optional[str] = None,
    expected_key_id: Optional[str] = None,
) -> str:
    settings = get_settings()
    active_kid = expected_key_id or settings.plate_encryption_key_id
    if key_id != active_kid:
        raise ValueError(f"Unknown plate encryption key_id '{key_id}'.")
    aes_key = decode_key_bytes(enc_key or settings.plate_encryption_key, min_bytes=32)[:32]
    nonce = base64.b64decode(nonce_b64.encode("ascii"))
    ct = base64.b64decode(ciphertext_b64.encode("ascii"))
    plaintext = AESGCM(aes_key).decrypt(nonce, ct, key_id.encode("utf-8"))
    return plaintext.decode("utf-8")


def hash_site_sensor_key(site_id: str, raw_sensor_key: str) -> str:
    """Domain-separated HMAC-SHA256 hash of a sensor API key bound to site_id."""
    settings = get_settings()
    pepper = settings.audit_signing_key.encode("utf-8")
    msg = f"{site_id}:{raw_sensor_key}".encode("utf-8")
    return hmac.new(pepper, msg, hashlib.sha256).hexdigest()


def verify_site_sensor_key(
    site_id: str,
    raw_sensor_key: str,
    stored_hashes: Iterable[str],
) -> bool:
    if not raw_sensor_key:
        return False
    candidate = hash_site_sensor_key(site_id, raw_sensor_key)
    for expected in stored_hashes:
        if hmac.compare_digest(candidate, expected):
            return True
    return False
