"""Scripted synthetic traffic simulator across all four KRSIP road-context sites.

Feeds normal and risky heavy-vehicle passes (overload, brake thermal overheat,
unreadable plate, missing sensor pass) across:
1. site-nh16-straight      (straight)
2. site-durgapur-bend      (normal_bend)
3. site-flyover-sharp      (sharp_bend)
4. site-vidyasagar-bridge  (bridge)

Usage:
    python -m tools.simulate_traffic --endpoint http://127.0.0.1:8000
    python -m tools.simulate_traffic --in-process
"""

import argparse
import hashlib
import json
import os
import sys
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import cv2
import httpx
import numpy as np


@dataclass(frozen=True)
class ScriptedTrafficVehicle:
    site_id: str
    road_context: str
    sensor_id: str
    media_kind: str  # "image" | "thermal_frame"
    plate: str
    vehicle_category: str
    simulate_risk: str  # "low" | "medium" | "high"
    measured_gvw_kg: Optional[float]
    thermal_peak_c: float
    hour_offset: int
    description: str
    simulate_unreadable: bool = False
    incomplete_only: bool = False


SCRIPTED_FOUR_SITE_TRAFFIC: List[ScriptedTrafficVehicle] = [
    ScriptedTrafficVehicle(
        site_id="site-nh16-straight",
        road_context="straight",
        sensor_id="CAM-NH16-ANPR-01",
        media_kind="image",
        plate="WB-XX-1234",
        vehicle_category="container_truck",
        simulate_risk="low",
        measured_gvw_kg=31200.0,
        thermal_peak_c=54.0,
        hour_offset=-2,
        description="Compliant container truck on NH-16 straight corridor",
    ),
    ScriptedTrafficVehicle(
        site_id="site-nh16-straight",
        road_context="straight",
        sensor_id="CAM-NH16-IR-01",
        media_kind="thermal_frame",
        plate="WB-XX-2401",
        vehicle_category="heavy_trailer",
        simulate_risk="high",
        measured_gvw_kg=44800.0,
        thermal_peak_c=138.0,
        hour_offset=-1,
        description="Overloaded heavy trailer + rear axle thermal overheat",
    ),
    ScriptedTrafficVehicle(
        site_id="site-durgapur-bend",
        road_context="normal_bend",
        sensor_id="CAM-DP-ANPR-01",
        media_kind="image",
        plate="WB-XX-3890",
        vehicle_category="cargo_lorry",
        simulate_risk="low",
        measured_gvw_kg=24100.0,
        thermal_peak_c=51.0,
        hour_offset=-2,
        description="Routine clear pass at Dankuni gentle bend",
    ),
    ScriptedTrafficVehicle(
        site_id="site-durgapur-bend",
        road_context="normal_bend",
        sensor_id="CAM-DP-IR-01",
        media_kind="thermal_frame",
        plate="WB-XX-4512",
        vehicle_category="oil_tanker",
        simulate_risk="medium",
        measured_gvw_kg=34500.0,
        thermal_peak_c=97.0,
        hour_offset=0,
        description="Oil tanker showing left-right brake asymmetry on bend",
    ),
    ScriptedTrafficVehicle(
        site_id="site-flyover-sharp",
        road_context="sharp_bend",
        sensor_id="CAM-AJC-ANPR-01",
        media_kind="image",
        plate="WB-XX-7710",
        vehicle_category="heavy_trailer",
        simulate_risk="low",
        measured_gvw_kg=29400.0,
        thermal_peak_c=58.0,
        hour_offset=-1,
        description="Cleared trailer approaching AJC Bose sharp ramp",
    ),
    ScriptedTrafficVehicle(
        site_id="site-flyover-sharp",
        road_context="sharp_bend",
        sensor_id="CAM-AJC-IR-01",
        media_kind="thermal_frame",
        plate="WB-XX-2401",
        vehicle_category="container_truck",
        simulate_risk="high",
        measured_gvw_kg=43200.0,
        thermal_peak_c=129.0,
        hour_offset=0,
        description="Critical brake thermal peak & overload before sharp curve",
    ),
    ScriptedTrafficVehicle(
        site_id="site-vidyasagar-bridge",
        road_context="bridge",
        sensor_id="CAM-VSB-ANPR-01",
        media_kind="image",
        plate="WB-XX-1234",
        vehicle_category="oil_tanker",
        simulate_risk="low",
        measured_gvw_kg=28800.0,
        thermal_peak_c=52.0,
        hour_offset=-1,
        description="Routine oil tanker cleared upstream of Vidyasagar Setu",
    ),
    ScriptedTrafficVehicle(
        site_id="site-vidyasagar-bridge",
        road_context="bridge",
        sensor_id="CAM-VSB-ANPR-01",
        media_kind="image",
        plate="UNREADABLE",
        vehicle_category="heavy_trailer",
        simulate_risk="high",
        measured_gvw_kg=46500.0,
        thermal_peak_c=134.0,
        hour_offset=0,
        description="Mud-obscured plate + overloaded trailer flagged for bridge stop",
        simulate_unreadable=True,
    ),
    ScriptedTrafficVehicle(
        site_id="site-vidyasagar-bridge",
        road_context="bridge",
        sensor_id="CAM-VSB-IR-01",
        media_kind="thermal_frame",
        plate="WB-XX-4512",
        vehicle_category="heavy_trailer",
        simulate_risk="high",
        measured_gvw_kg=None,
        thermal_peak_c=126.0,
        hour_offset=0,
        description="Single-sensor thermal fault with WIM/ANPR unavailable (missing modules)",
        incomplete_only=True,
    ),
]


def render_synthetic_evidence_frame(vehicle: ScriptedTrafficVehicle) -> tuple[bytes, str, str]:
    """Generate a synthetic, government-UI-friendly schematic CCTV or IR evidence frame."""
    h, w = 240, 384
    if vehicle.media_kind == "thermal_frame":
        img = np.full((h, w, 3), (38, 28, 22), dtype=np.uint8)
        cv2.rectangle(img, (24, 34), (w - 24, h - 34), (110, 95, 80), 1)
        hotspot_color = (40, 70, 220) if vehicle.simulate_risk == "high" else (40, 150, 210)
        cv2.circle(img, (115, 145), 34, hotspot_color, -1)
        cv2.circle(img, (265, 145), 22, (65, 110, 130), -1)
        cv2.putText(img, "SYNTHETIC IR BRAKE/HUB FRAME", (28, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1)
        cv2.putText(
            img,
            f"SITE: {vehicle.site_id} ({vehicle.road_context.upper()})",
            (28, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (215, 225, 235),
            1,
        )
        cv2.putText(
            img,
            f"PEAK TEMP: {vehicle.thermal_peak_c:.1f} C | {vehicle.vehicle_category}",
            (28, 220),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (240, 210, 170),
            1,
        )
        ok, buf = cv2.imencode(".png", img)
        assert ok
        return buf.tobytes(), "image/png", "synthetic_thermal.png"

    img = np.full((h, w, 3), (236, 240, 245), dtype=np.uint8)
    cv2.rectangle(img, (16, 16), (w - 16, h - 16), (42, 58, 128), 2)
    cv2.rectangle(img, (16, 16), (w - 16, 48), (15, 23, 42), -1)
    cv2.putText(img, "KRSIP SYNTHETIC CORRIDOR SCREENING", (26, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (245, 245, 245), 1)
    cv2.putText(img, f"Site: {vehicle.site_id}", (28, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (25, 35, 55), 1)
    cv2.putText(img, f"Road Context: {vehicle.road_context}", (28, 104), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (25, 35, 55), 1)
    plate_txt = "UNREADABLE" if vehicle.simulate_unreadable else vehicle.plate
    cv2.rectangle(img, (28, 120), (225, 162), (255, 248, 214), -1)
    cv2.rectangle(img, (28, 120), (225, 162), (100, 116, 139), 1)
    cv2.putText(img, plate_txt, (40, 148), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (15, 23, 42), 2)
    gvw_label = f"WIM GVW: {int(vehicle.measured_gvw_kg)} kg" if vehicle.measured_gvw_kg else "WIM: N/A (MISSING)"
    cv2.putText(img, gvw_label, (28, 195), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (51, 65, 85), 1)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes(), "image/jpeg", "synthetic_anpr.jpg"


def run_scripted_traffic_via_upload(
    *,
    upload_fn: Callable[[Dict[str, str], Dict[str, str], str, bytes, str], tuple[int, Dict[str, Any]]],
    run_tag: Optional[str] = None,
    base_time: Optional[datetime] = None,
) -> List[Dict[str, Any]]:
    """Submit all 9 scripted vehicles across 4 sites via the upload ingestion interface."""
    tag = run_tag or uuid.uuid4().hex[:6].upper()
    now_ref = (base_time or datetime.now(timezone.utc)).replace(minute=15, second=0, microsecond=0)
    outcomes: List[Dict[str, Any]] = []

    for idx, v in enumerate(SCRIPTED_FOUR_SITE_TRAFFIC):
        raw_bytes, mime, filename = render_synthetic_evidence_frame(v)
        pass_id = f"PASS-SIM-{tag}-{idx + 1:02d}"
        captured_at = now_ref + timedelta(hours=v.hour_offset, minutes=idx * 3)
        meta: Dict[str, Any] = {
            "simulate_risk": v.simulate_risk,
            "simulate_unreadable": v.simulate_unreadable,
            "plate": v.plate,
            "vehicle_category": v.vehicle_category,
            "simulator_description": v.description,
            "incomplete_only": v.incomplete_only,
        }
        if v.measured_gvw_kg is not None and not v.incomplete_only:
            meta["measured_gvw_kg"] = v.measured_gvw_kg

        sha = hashlib.sha256(raw_bytes).hexdigest()[:12]
        idem_key = f"sim-{tag}-{v.site_id}-{idx + 1:02d}-{sha}"
        headers = {"Idempotency-Key": idem_key}
        form_data = {
            "media_kind": v.media_kind,
            "site_id": v.site_id,
            "sensor_id": v.sensor_id,
            "pass_id": pass_id,
            "is_synthetic": "true",
            "captured_at": captured_at.isoformat(),
            "metadata_json": json.dumps(meta),
        }
        status_code, body = upload_fn(headers, form_data, filename, raw_bytes, mime)
        outcomes.append(
            {
                "pass_id": pass_id,
                "site_id": v.site_id,
                "road_context": v.road_context,
                "simulate_risk": v.simulate_risk,
                "status_code": status_code,
                "response": body,
            }
        )
    return outcomes


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run scripted synthetic heavy-vehicle traffic across all 4 KRSIP road contexts."
    )
    parser.add_argument("--endpoint", default="http://127.0.0.1:8000", help="Base URL of KRSIP API.")
    parser.add_argument(
        "--sensor-key",
        default=os.getenv("KRSIP_SENSOR_INGEST_KEY", "dev-sensor-ingest-key-pilot-01"),
        help="Sensor ingest key for X-Sensor-Key authentication.",
    )
    parser.add_argument(
        "--in-process",
        action="store_true",
        help="Run upload + worker consumer in-process against local configured DB without an external server.",
    )
    args = parser.parse_args(argv)

    if args.in_process:
        from fastapi.testclient import TestClient

        import services.api.main as api_main
        from services.common.database import SessionLocal
        from services.worker.consumer import AnalysisWorkerConsumer

        app = api_main.create_app()
        with TestClient(app) as client:
            def _tc_upload(hdrs, form, fname, raw, mime):
                r = client.post(
                    "/api/v1/ingest/upload",
                    headers={**hdrs, "X-Sensor-Key": args.sensor_key},
                    data=form,
                    files={"file": (fname, raw, mime)},
                )
                return r.status_code, r.json()

            submitted = run_scripted_traffic_via_upload(upload_fn=_tc_upload)
            consumer = AnalysisWorkerConsumer(
                queue=app.state.analysis_queue,
                session_factory=SessionLocal,
                staging_buffer=app.state.staging_buffer,
                object_storage=app.state.object_storage,
                ingest_signal_fn=lambda db_s, s, sb, is_syn: api_main._ingest_signal_for_pass(
                    db_s, s, sb, is_synthetic=is_syn
                ),
            )
            drained = consumer.drain_available(max_jobs=50)
            print(
                json.dumps(
                    {
                        "mode": "in_process",
                        "sites_covered": sorted({x["site_id"] for x in submitted}),
                        "submitted_count": len(submitted),
                        "worker_processed": len(drained),
                        "flagged_persisted": sum(1 for d in drained if d.get("persisted")),
                    },
                    indent=2,
                )
            )
        return 0

    base = args.endpoint.rstrip("/")
    upload_url = f"{base}/api/v1/ingest/upload"

    def _http_upload(hdrs, form, fname, raw, mime):
        with httpx.Client(timeout=30.0) as client:
            r = client.post(
                upload_url,
                headers={**hdrs, "X-Sensor-Key": args.sensor_key},
                data=form,
                files={"file": (fname, raw, mime)},
            )
        try:
            body = r.json()
        except Exception:
            body = {"detail": r.text}
        return r.status_code, body

    submitted = run_scripted_traffic_via_upload(upload_fn=_http_upload)
    failed = [x for x in submitted if x["status_code"] not in (200, 201, 202)]
    print(
        json.dumps(
            {
                "mode": "http",
                "endpoint": upload_url,
                "sites_covered": sorted({x["site_id"] for x in submitted}),
                "submitted_count": len(submitted),
                "failed_count": len(failed),
                "results": [
                    {
                        "pass_id": x["pass_id"],
                        "site_id": x["site_id"],
                        "road_context": x["road_context"],
                        "status_code": x["status_code"],
                        "job_id": x["response"].get("job_id"),
                    }
                    for x in submitted
                ],
            },
            indent=2,
        )
    )
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
