import { useEffect, useRef } from "react";
import L from "leaflet";
import type { SiteInfo } from "../types";

interface CorridorMapProps {
  sites: SiteInfo[];
}

export function CorridorMap({ sites }: CorridorMapProps) {
  const mapContainerRef = useRef<HTMLDivElement | null>(null);
  const mapInstanceRef = useRef<L.Map | null>(null);

  useEffect(() => {
    if (!mapContainerRef.current) return;
    if (mapInstanceRef.current) {
      mapInstanceRef.current.remove();
      mapInstanceRef.current = null;
    }

    const primary = sites[0];
    const center: [number, number] = primary
      ? [primary.latitude, primary.longitude]
      : [22.5562, 88.3292];

    const map = L.map(mapContainerRef.current).setView(center, 14);
    mapInstanceRef.current = map;

    L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
      attribution: "&copy; OpenStreetMap contributors",
      maxZoom: 18,
    }).addTo(map);

    sites.forEach((site) => {
      const markerColor = site.high_risk_count > 0 ? "#991b1b" : "#1e3a8a";
      L.circleMarker([site.latitude, site.longitude], {
        radius: 12,
        color: markerColor,
        weight: 2,
        fillColor: markerColor,
        fillOpacity: 0.25,
      })
        .addTo(map)
        .bindPopup(
          `<div style="font-family:Segoe UI,sans-serif;font-size:12px;">
            <strong>${site.name}</strong><br/>
            Corridor: ${site.corridor}<br/>
            High Risk Alerts: <strong>${site.high_risk_count}</strong> | Pending: <strong>${site.pending_count}</strong>
          </div>`
        );
    });

    return () => {
      map.remove();
      mapInstanceRef.current = null;
    };
  }, [sites]);

  return (
    <div style={{ display: "grid", gap: "16px" }}>
      <div className="panel">
        <div className="panel-header">
          <h2 className="panel-title">Screening Checkpoints &amp; Protected Corridor Map</h2>
          <span className="badge badge-pending">Phase 1 Active Approach</span>
        </div>
        <div
          ref={mapContainerRef}
          style={{ height: "420px", width: "100%", background: "#e2e8f0" }}
        />
      </div>

      <div className="panel">
        <div className="panel-header">
          <h3 className="panel-title">Pilot Site Sensor Inventory</h3>
        </div>
        <div style={{ padding: "12px 16px" }}>
          <table className="data-table">
            <thead>
              <tr>
                <th>Site ID</th>
                <th>Approach / Protected Segment</th>
                <th>ANPR / Visible</th>
                <th>Thermal IR</th>
                <th>WIM Sensor</th>
                <th>Body Zones &amp; Homography</th>
                <th>Passes</th>
                <th>High Risk</th>
                <th>Pending</th>
              </tr>
            </thead>
            <tbody>
              {sites.map((s) => (
                <tr key={s.site_id}>
                  <td className="mono">{s.site_id}</td>
                  <td>
                    <strong>{s.name}</strong>
                    <div style={{ fontSize: "12px", color: "#475569" }}>{s.corridor}</div>
                  </td>
                  <td className="mono">
                    {s.sensors.anpr_camera_id}
                    {s.sensors.visible_camera_id ? ` / ${s.sensors.visible_camera_id}` : ""}
                  </td>
                  <td className="mono">{s.sensors.thermal_camera_id}</td>
                  <td className="mono">{s.sensors.wim_sensor_id}</td>
                  <td style={{ fontSize: "11px" }} className="mono">
                    <div>{(s.body_zones || []).join(", ")}</div>
                    <div style={{ color: "#64748b" }}>
                      H: {s.homography_calibration?.calibration_id || "default"} (
                      {s.homography_calibration?.calibrated ? "calibrated" : "uncalibrated"})
                    </div>
                  </td>
                  <td className="mono">{s.total_passes}</td>
                  <td>
                    <span className="badge badge-high">{s.high_risk_count}</span>
                  </td>
                  <td className="mono">{s.pending_count}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
