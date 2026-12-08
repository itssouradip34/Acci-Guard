"""Indian license plate normalization and regex validation.

Adapted from ResQ-Guard plate_ocr validation logic, without plate fabrication.
"""

import re
from typing import Tuple

INDIAN_STATE_CODES = {
    "AN", "AP", "AR", "AS", "BR", "CH", "CG", "DD", "DN", "DL",
    "GA", "GJ", "HR", "HP", "JK", "JH", "KA", "KL", "LA", "LD",
    "MP", "MH", "MN", "ML", "MZ", "NL", "OD", "PY", "PB", "RJ",
    "SK", "TN", "TS", "TR", "UP", "UK", "WB", "BH",
}

# Standard Indian registration format (e.g. WB01AB1234, WB12C4567, 22BH1234AA)
# Plus explicit support for synthetic demo format WB-XX-1234 -> WBXX1234.
INDIAN_PLATE_PATTERN = re.compile(
    r"^(?:([A-Z]{2})[0-9]{1,2}[A-Z]{1,3}[0-9]{4}|([0-9]{2}BH[0-9]{4}[A-Z]{1,2})|(WBXX[0-9]{4}))$"
)


def normalize_plate_text(raw_text: str) -> str:
    if not raw_text:
        return ""
    return re.sub(r"[^A-Z0-9]", "", raw_text.upper())


def format_plate_display(raw_text: str) -> str:
    norm = normalize_plate_text(raw_text)
    if norm.startswith("WBXX") and len(norm) == 8:
        return f"WB-XX-{norm[4:]}"
    return norm or "UNREADABLE"


def validate_indian_plate(plate_text: str) -> Tuple[bool, str]:
    norm = normalize_plate_text(plate_text)
    if not norm:
        return False, "Empty plate text"
    match = INDIAN_PLATE_PATTERN.match(norm)
    if not match:
        return False, "Does not match Indian registration format"
    if norm.startswith("WBXX"):
        return True, "Valid synthetic demo plate (WB-XX-####)"
    if len(norm) >= 4 and norm[2:4] == "BH":
        return True, "Valid Bharat (BH) series plate"
    if norm[:2] in INDIAN_STATE_CODES:
        return True, f"Valid {norm[:2]} state registration format"
    return False, "Unrecognized state prefix"
