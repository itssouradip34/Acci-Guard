"""Security, RBAC authentication, plate privacy masking, and HMAC audit signing."""

import hashlib
import hmac
import json
import os
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional

import jwt
from fastapi import Depends, Header, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel

from .config import get_settings
from .crypto import verify_site_sensor_key
from .schemas import OfficerRole

bearer_scheme = HTTPBearer(auto_error=False)


class AuthenticatedUser(BaseModel):
    user_id: str
    display_name: str
    role: OfficerRole
    badge_number: str


def hash_password(password: str, salt: Optional[str] = None) -> str:
    salt_hex = salt or os.urandom(16).hex()
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt_hex.encode("utf-8"), 120_000)
    return f"{salt_hex}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        salt_hex, expected_hex = stored_hash.split("$", 1)
    except ValueError:
        return False
    computed = hash_password(password, salt=salt_hex).split("$", 1)[1]
    return hmac.compare_digest(computed, expected_hex)


# Pilot user directory (local dev/pilot only; replace with OIDC / SSO in production)
_PILOT_USERS: Dict[str, Dict[str, str]] = {
    "officer_kol_01": {
        "display_name": "SI A. Chatterjee (Traffic)",
        "role": "traffic_officer",
        "badge_number": "KP-TRF-1042",
        "password_hash": hash_password("KrsipOfficer@2026", salt="krsip_dev_salt_01"),
    },
    "rto_wb_01": {
        "display_name": "MVI S. Sen (West Bengal RTO)",
        "role": "rto_inspector",
        "badge_number": "WB-MVI-0318",
        "password_hash": hash_password("KrsipRto@2026", salt="krsip_dev_salt_02"),
    },
    "supervisor_hq": {
        "display_name": "DCP Traffic Control HQ",
        "role": "supervisor",
        "badge_number": "KP-HQ-0019",
        "password_hash": hash_password("KrsipSuper@2026", salt="krsip_dev_salt_03"),
    },
    "auditor_01": {
        "display_name": "Road Safety & DPDP Auditor",
        "role": "auditor",
        "badge_number": "AUD-WB-0007",
        "password_hash": hash_password("KrsipAudit@2026", salt="krsip_dev_salt_04"),
    },
    "admin_01": {
        "display_name": "KRSIP System Administrator",
        "role": "admin",
        "badge_number": "SYS-ADM-0001",
        "password_hash": hash_password("KrsipAdmin@2026", salt="krsip_dev_salt_05"),
    },
}


def authenticate_pilot_user(username: str, password: str) -> Optional[AuthenticatedUser]:
    settings = get_settings()
    if (
        settings.env.lower() == "production"
        or settings.auth_mode != "demo_pilot"
        or settings.allow_demo_users is False
    ):
        return None
    record = _PILOT_USERS.get(username.strip())
    if not record or not verify_password(password, record["password_hash"]):
        return None
    return AuthenticatedUser(
        user_id=username.strip(),
        display_name=record["display_name"],
        role=record["role"],  # type: ignore[arg-type]
        badge_number=record["badge_number"],
    )


def create_access_token(user: AuthenticatedUser) -> str:
    settings = get_settings()
    now = datetime.now(timezone.utc)
    payload = {
        "sub": user.user_id,
        "name": user.display_name,
        "role": user.role,
        "badge": user.badge_number,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(minutes=settings.jwt_expire_minutes)).timestamp()),
    }
    return jwt.encode(payload, settings.jwt_secret, algorithm=settings.jwt_algorithm)


def decode_access_token(token: str) -> AuthenticatedUser:
    settings = get_settings()
    try:
        payload = jwt.decode(token, settings.jwt_secret, algorithms=[settings.jwt_algorithm])
        return AuthenticatedUser(
            user_id=str(payload["sub"]),
            display_name=str(payload.get("name", payload["sub"])),
            role=payload["role"],
            badge_number=str(payload.get("badge", "N/A")),
        )
    except jwt.PyJWTError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired authentication token.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc


def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme),
) -> AuthenticatedUser:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required. Provide Bearer JWT.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return decode_access_token(credentials.credentials)


def require_roles(*allowed_roles: OfficerRole):
    def _dependency(user: AuthenticatedUser = Depends(get_current_user)) -> AuthenticatedUser:
        if user.role not in allowed_roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Role '{user.role}' is not permitted for this action.",
            )
        return user

    return _dependency


def verify_sensor_ingest_key(
    x_sensor_key: Optional[str] = Header(default=None, alias="X-Sensor-Key"),
) -> str:
    if not x_sensor_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Valid X-Sensor-Key required for sensor signal ingestion.",
        )
    return x_sensor_key


def assert_site_sensor_authorized(
    site_id: str,
    raw_sensor_key: str,
    stored_hashes: list[str],
) -> None:
    if not verify_site_sensor_key(site_id, raw_sensor_key, stored_hashes):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Invalid X-Sensor-Key for site '{site_id}'.",
        )


def normalize_plate(plate: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", plate.upper())


def hash_plate(plate: str) -> str:
    norm = normalize_plate(plate)
    if not norm:
        return ""
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def mask_plate(plate: str) -> str:
    norm = normalize_plate(plate)
    if not norm or norm == "UNREADABLE":
        return "UNREADABLE"
    if len(norm) >= 8:
        return f"{norm[:2]}-{norm[2:4]}-****"
    return f"{norm[:2]}-**-****"


def sign_audit_payload(
    actor_id: str,
    actor_role: str,
    action: str,
    target_type: str,
    target_id: Optional[str],
    details: Dict[str, Any],
    created_at_iso: str,
) -> str:
    settings = get_settings()
    canonical = json.dumps(
        {
            "actor_id": actor_id,
            "actor_role": actor_role,
            "action": action,
            "target_type": target_type,
            "target_id": target_id,
            "details": details,
            "created_at": created_at_iso,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hmac.new(
        settings.audit_signing_key.encode("utf-8"),
        canonical.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
