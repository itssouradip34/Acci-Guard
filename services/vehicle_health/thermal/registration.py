"""Visible-to-thermal camera registration using stored per-site homography matrices.

Maps visible-camera bounding boxes [x1, y1, x2, y2] (from visual_wheel or visual_body)
into thermal-camera pixel coordinates for cross-modal ROI temperature lookup.
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

from services.common.config import (
    HomographyCalibration,
    PilotSiteConfig,
    load_pilot_site_config,
    load_risk_rules_catalog,
)


def resolve_site_homography(
    site_id: str,
    site_config: Optional[PilotSiteConfig] = None,
) -> HomographyCalibration:
    """Resolve stored per-site homography calibration (site catalog override -> pilot default)."""
    catalog = load_risk_rules_catalog()
    for site_def in catalog.sites:
        if site_def.site_id == site_id:
            return site_def.homography_calibration
    cfg = site_config or load_pilot_site_config()
    return cfg.site.homography_calibration


def estimate_homography_from_correspondences(
    visible_points: Sequence[Sequence[float]],
    thermal_points: Sequence[Sequence[float]],
) -> List[List[float]]:
    """Estimate a 3x3 planar homography mapping visible points -> thermal points."""
    if len(visible_points) < 4 or len(visible_points) != len(thermal_points):
        raise ValueError("Need at least 4 matching (visible, thermal) point pairs to estimate homography.")
    src = np.asarray(visible_points, dtype=np.float64)
    dst = np.asarray(thermal_points, dtype=np.float64)
    if src.shape[1] != 2 or dst.shape[1] != 2:
        raise ValueError("Correspondence points must have shape (N, 2).")
    matrix, _mask = cv2.findHomography(src, dst, method=0)
    if matrix is None or not np.all(np.isfinite(matrix)):
        raise ValueError("Could not solve finite planar homography from correspondences.")
    return [[round(float(v), 6) for v in row] for row in matrix.tolist()]


def map_visible_box_to_thermal(
    bbox_xyxy: Sequence[float],
    calibration: Union[HomographyCalibration, Sequence[Sequence[float]]],
    *,
    thermal_resolution: Optional[Tuple[int, int]] = None,
) -> Dict[str, Any]:
    """Project all 4 corners of a visible [x1, y1, x2, y2] box into thermal coordinates."""
    if len(bbox_xyxy) != 4:
        raise ValueError("bbox_xyxy must contain exactly 4 coordinates [x1, y1, x2, y2].")
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"Invalid visible bbox_xyxy coordinates: {bbox_xyxy}")

    if isinstance(calibration, HomographyCalibration):
        h_mat = np.asarray(calibration.matrix_3x3, dtype=np.float64)
        res = thermal_resolution or calibration.thermal_resolution
        calibration_id = calibration.calibration_id
    else:
        h_mat = np.asarray(calibration, dtype=np.float64)
        res = thermal_resolution
        calibration_id = "explicit-matrix"

    if h_mat.shape != (3, 3):
        raise ValueError(f"Homography matrix must be 3x3, got {h_mat.shape}.")
    if abs(float(np.linalg.det(h_mat))) < 1e-12:
        raise ValueError("Singular homography matrix cannot map boxes reliably.")

    corners = np.array(
        [
            [x1, y1, 1.0],
            [x2, y1, 1.0],
            [x2, y2, 1.0],
            [x1, y2, 1.0],
        ],
        dtype=np.float64,
    )
    projected = (h_mat @ corners.T).T
    w = projected[:, 2]
    if np.any(np.abs(w) < 1e-9):
        raise ValueError("Projective division near zero while mapping box to thermal plane.")

    xs = projected[:, 0] / w
    ys = projected[:, 1] / w

    min_x = float(np.min(xs))
    min_y = float(np.min(ys))
    max_x = float(np.max(xs))
    max_y = float(np.max(ys))
    clipped = False

    if res is not None:
        max_w, max_h = float(res[0]), float(res[1])
        clamped_x1 = max(0.0, min(max_w, min_x))
        clamped_y1 = max(0.0, min(max_h, min_y))
        clamped_x2 = max(0.0, min(max_w, max_x))
        clamped_y2 = max(0.0, min(max_h, max_y))
        if (clamped_x1, clamped_y1, clamped_x2, clamped_y2) != (min_x, min_y, max_x, max_y):
            clipped = True
        min_x, min_y, max_x, max_y = clamped_x1, clamped_y1, clamped_x2, clamped_y2

    area_px = max(0.0, max_x - min_x) * max(0.0, max_y - min_y)
    return {
        "calibration_id": calibration_id,
        "source_visible_box": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
        "thermal_box": [round(min_x, 2), round(min_y, 2), round(max_x, 2), round(max_y, 2)],
        "projected_corners": [
            [round(float(xs[i]), 2), round(float(ys[i]), 2)] for i in range(4)
        ],
        "clipped": clipped,
        "area_px": round(area_px, 2),
        "valid": area_px > 0.0,
    }
