import React, { useEffect, useRef, useState } from "react";
import { Camera, RefreshCw, Shield, Upload, VideoOff } from "lucide-react";
import { screenCameraImage, type WebcamScreenResponse } from "../api";

interface LiveCameraTestProps {
  token: string;
  canReviewAlerts: boolean;
  onPassSubmitted: (eventId: string) => void;
}

export function LiveCameraTest({ token, canReviewAlerts, onPassSubmitted }: LiveCameraTestProps) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);

  const [cameraActive, setCameraActive] = useState(false);
  const [cameraError, setCameraError] = useState("");
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<WebcamScreenResponse | null>(null);
  const [capturedDataUrl, setCapturedDataUrl] = useState<string>("");

  // Sensor test controls (explicitly marked as simulated inputs alongside real ANPR webcam)
  const [includeSimulatedWim, setIncludeSimulatedWim] = useState(true);
  const [measuredGvwKg, setMeasuredGvwKg] = useState(39500);
  const [speedKmh, setSpeedKmh] = useState(36);
  const [includeSimulatedThermal, setIncludeSimulatedThermal] = useState(true);
  const [ambientTempC, setAmbientTempC] = useState(31);
  const [leftBrakeTempC, setLeftBrakeTempC] = useState(124);
  const [rightBrakeTempC, setRightBrakeTempC] = useState(69);
  const [recentBraking, setRecentBraking] = useState(false);
  const [ocrFallback, setOcrFallback] = useState(true);
  const [submitPass, setSubmitPass] = useState(true);

  const stopWebcam = () => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    setCameraActive(false);
  };

  useEffect(() => {
    return () => {
      stopWebcam();
    };
  }, []);

  const startWebcam = async () => {
    setCameraError("");
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "environment", width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: false,
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }
      setCameraActive(true);
    } catch (err) {
      setCameraError(
        err instanceof Error
          ? `Could not access laptop webcam: ${err.message}`
          : "Could not access laptop webcam."
      );
    }
  };

  const runScreeningOnDataUrl = async (dataUrl: string) => {
    setBusy(true);
    setCameraError("");
    setCapturedDataUrl(dataUrl);
    try {
      const res = await screenCameraImage(token, {
        image_base64: dataUrl,
        ocr_full_frame_fallback: ocrFallback,
        submit_pass: submitPass,
        measured_gvw_kg: includeSimulatedWim ? measuredGvwKg : undefined,
        speed_kmh: speedKmh,
        left_wheel_temp_c: includeSimulatedThermal ? leftBrakeTempC : undefined,
        right_wheel_temp_c: includeSimulatedThermal ? rightBrakeTempC : undefined,
        ambient_temp_c: ambientTempC,
        recent_braking: recentBraking,
      });
      setResult(res);
    } catch (err) {
      setCameraError(err instanceof Error ? err.message : "Screening failed");
    } finally {
      setBusy(false);
    }
  };

  const handleCaptureFrame = async () => {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    if (!video || !canvas || video.videoWidth === 0) return;
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    const dataUrl = canvas.toDataURL("image/jpeg", 0.9);
    await runScreeningOnDataUrl(dataUrl);
  };

  const handleFileUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === "string") {
        void runScreeningOnDataUrl(reader.result);
      }
    };
    reader.readAsDataURL(file);
  };

  // Draw detected YOLO bounding boxes onto preview canvas when result updates
  useEffect(() => {
    if (!capturedDataUrl || !canvasRef.current) return;
    const canvas = canvasRef.current;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const img = new Image();
    img.onload = () => {
      canvas.width = img.width;
      canvas.height = img.height;
      ctx.drawImage(img, 0, 0);
      const boxes = result?.anpr_signal.metadata.detected_boxes || [];
      boxes.forEach((b) => {
        const [x1, y1, x2, y2] = b.bbox;
        ctx.strokeStyle = "#1e3a8a";
        ctx.lineWidth = 3;
        ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
        ctx.fillStyle = "#1e3a8a";
        ctx.fillRect(x1, Math.max(0, y1 - 22), 170, 22);
        ctx.fillStyle = "#ffffff";
        ctx.font = "bold 12px Segoe UI, sans-serif";
        ctx.fillText(
          `PLATE ${(b.confidence * 100).toFixed(0)}%`,
          x1 + 6,
          Math.max(15, y1 - 6)
        );
      });
    };
    img.src = capturedDataUrl;
  }, [capturedDataUrl, result]);

  return (
    <div style={{ display: "grid", gap: "16px" }}>
      <div className="oversight-banner">
        <Shield size={16} />
        <span>
          <strong>Live Hardware Honesty Notice:</strong> Your laptop RGB webcam runs real{" "}
          <code>YOLOv8 (license_plate_yolov8.pt) + EasyOCR</code> for ANPR. Because a laptop webcam has no
          infrared thermal sensor or weighbridge, Load (WIM) and Thermal IR inputs below are adjustable test
          controls for end-to-end verification.
        </span>
      </div>

      {!canReviewAlerts && (
        <div className="badge badge-medium" style={{ padding: "10px 14px", textTransform: "none" }}>
          Auditor role is read-only. Sign in as Traffic Officer, RTO Inspector, or Supervisor to submit live
          camera screening passes.
        </div>
      )}

      {cameraError && (
        <div className="badge badge-high" style={{ padding: "10px 14px", textTransform: "none" }}>
          {cameraError}
        </div>
      )}

      <div className="split-workspace" style={{ gridTemplateColumns: "1.15fr 1fr" }}>
        <section className="panel">
          <div className="panel-header">
            <h2 className="panel-title">1. Laptop Webcam / Image ANPR Input</h2>
            <div style={{ display: "flex", gap: "8px" }}>
              {!cameraActive ? (
                <button
                  type="button"
                  className="btn btn-primary"
                  disabled={!canReviewAlerts}
                  onClick={() => void startWebcam()}
                >
                  <Camera size={14} /> Start Webcam
                </button>
              ) : (
                <button type="button" className="btn btn-secondary" onClick={stopWebcam}>
                  <VideoOff size={14} /> Stop Webcam
                </button>
              )}
              <label className="btn btn-secondary" style={{ cursor: canReviewAlerts ? "pointer" : "not-allowed" }}>
                <Upload size={14} /> Upload Image
                <input
                  type="file"
                  accept="image/*"
                  disabled={!canReviewAlerts || busy}
                  onChange={handleFileUpload}
                  style={{ display: "none" }}
                />
              </label>
            </div>
          </div>

          <div style={{ padding: "16px", display: "grid", gap: "12px" }}>
            <div
              style={{
                background: "#0f172a",
                borderRadius: "4px",
                overflow: "hidden",
                minHeight: "280px",
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
                position: "relative",
              }}
            >
              <video
                ref={videoRef}
                muted
                playsInline
                style={{
                  width: "100%",
                  maxHeight: "340px",
                  display: cameraActive ? "block" : "none",
                }}
              />
              {!cameraActive && (
                <div style={{ color: "#cbd5e1", fontSize: "13px", padding: "24px", textAlign: "center" }}>
                  Click <strong>Start Webcam</strong> and hold a printed or phone-screen Indian plate (e.g.{" "}
                  <span className="mono">WB-XX-2401</span> or <span className="mono">WB01AB1234</span>) in
                  front of your laptop camera, or upload a vehicle image.
                </div>
              )}
            </div>

            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "12px" }}>
              <label style={{ fontSize: "12px", display: "flex", alignItems: "center", gap: "6px" }}>
                <input
                  type="checkbox"
                  checked={ocrFallback}
                  onChange={(e) => setOcrFallback(e.target.checked)}
                />
                Allow full-frame OCR fallback if no full vehicle body is visible in webcam
              </label>

              <button
                type="button"
                className="btn btn-primary"
                disabled={!cameraActive || !canReviewAlerts || busy}
                onClick={() => void handleCaptureFrame()}
              >
                <RefreshCw size={14} /> {busy ? "Running YOLOv8 + OCR..." : "Capture & Screen Frame"}
              </button>
            </div>

            <div>
              <div style={{ fontSize: "11px", fontWeight: 700, color: "#64748b", marginBottom: "6px" }}>
                CAPTURED FRAME &amp; YOLOV8 BOUNDING BOX PREVIEW
              </div>
              <canvas
                ref={canvasRef}
                style={{
                  width: "100%",
                  maxHeight: "300px",
                  objectFit: "contain",
                  background: "#f8fafc",
                  border: "1px solid #cbd5e1",
                  borderRadius: "4px",
                }}
              />
            </div>
          </div>
        </section>

        <section className="panel">
          <div className="panel-header">
            <h2 className="panel-title">2. Paired Sensor Inputs &amp; Screening Result</h2>
          </div>
          <div style={{ padding: "16px", display: "grid", gap: "14px" }}>
            <div style={{ border: "1px solid #e2e8f0", borderRadius: "4px", padding: "12px", background: "#f8fafc" }}>
              <label style={{ fontWeight: 700, fontSize: "12px", display: "flex", alignItems: "center", gap: "6px" }}>
                <input
                  type="checkbox"
                  checked={includeSimulatedWim}
                  onChange={(e) => setIncludeSimulatedWim(e.target.checked)}
                />
                Include Simulated WIM Weighbridge Input
              </label>
              {includeSimulatedWim && (
                <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "10px", marginTop: "8px" }}>
                  <label style={{ fontSize: "12px" }}>
                    Measured GVW (kg)
                    <input
                      type="number"
                      value={measuredGvwKg}
                      onChange={(e) => setMeasuredGvwKg(Number(e.target.value))}
                      style={{ width: "100%", padding: "6px", border: "1px solid #cbd5e1", borderRadius: "4px" }}
                    />
                  </label>
                  <label style={{ fontSize: "12px" }}>
                    Pass Speed (km/h)
                    <input
                      type="number"
                      value={speedKmh}
                      onChange={(e) => setSpeedKmh(Number(e.target.value))}
                      style={{ width: "100%", padding: "6px", border: "1px solid #cbd5e1", borderRadius: "4px" }}
                    />
                  </label>
                </div>
              )}
            </div>

            <div style={{ border: "1px solid #e2e8f0", borderRadius: "4px", padding: "12px", background: "#f8fafc" }}>
              <label style={{ fontWeight: 700, fontSize: "12px", display: "flex", alignItems: "center", gap: "6px" }}>
                <input
                  type="checkbox"
                  checked={includeSimulatedThermal}
                  onChange={(e) => setIncludeSimulatedThermal(e.target.checked)}
                />
                Include Simulated IR Brake Thermal Input
              </label>
              {includeSimulatedThermal && (
                <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: "8px", marginTop: "8px" }}>
                  <label style={{ fontSize: "12px" }}>
                    Left Brake (°C)
                    <input
                      type="number"
                      value={leftBrakeTempC}
                      onChange={(e) => setLeftBrakeTempC(Number(e.target.value))}
                      style={{ width: "100%", padding: "6px", border: "1px solid #cbd5e1", borderRadius: "4px" }}
                    />
                  </label>
                  <label style={{ fontSize: "12px" }}>
                    Right Brake (°C)
                    <input
                      type="number"
                      value={rightBrakeTempC}
                      onChange={(e) => setRightBrakeTempC(Number(e.target.value))}
                      style={{ width: "100%", padding: "6px", border: "1px solid #cbd5e1", borderRadius: "4px" }}
                    />
                  </label>
                  <label style={{ fontSize: "12px" }}>
                    Ambient (°C)
                    <input
                      type="number"
                      value={ambientTempC}
                      onChange={(e) => setAmbientTempC(Number(e.target.value))}
                      style={{ width: "100%", padding: "6px", border: "1px solid #cbd5e1", borderRadius: "4px" }}
                    />
                  </label>
                  <label style={{ fontSize: "12px", gridColumn: "1 / -1", display: "flex", alignItems: "center", gap: "6px" }}>
                    <input
                      type="checkbox"
                      checked={recentBraking}
                      onChange={(e) => setRecentBraking(e.target.checked)}
                    />
                    Recent downhill/approach braking observed
                  </label>
                </div>
              )}
            </div>

            <label style={{ fontSize: "12px", display: "flex", alignItems: "center", gap: "6px", fontWeight: 600 }}>
              <input
                type="checkbox"
                checked={submitPass}
                onChange={(e) => setSubmitPass(e.target.checked)}
              />
              Persist pass to Risk Engine &amp; Officer Alert Queue
            </label>

            {result && (
              <div style={{ border: "1px solid #cbd5e1", borderRadius: "4px", padding: "12px", display: "grid", gap: "8px" }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                  <span className="mono" style={{ fontWeight: 800, fontSize: "16px" }}>
                    {result.anpr_signal.plate || "UNREADABLE"}
                  </span>
                  {result.risk_event && (
                    <span className={`badge badge-${result.risk_event.risk_level}`}>
                      {result.risk_event.risk_level} · {result.risk_event.risk_score.toFixed(2)}
                    </span>
                  )}
                </div>
                <div style={{ fontSize: "12px", color: "#334155" }} className="mono">
                  Mode: {result.anpr_signal.metadata.detection_mode || "anpr"} | Finding:{" "}
                  {result.anpr_signal.finding} | Plate Conf:{" "}
                  {((result.anpr_signal.plate_confidence ?? 0) * 100).toFixed(0)}%
                </div>
                {result.anpr_signal.metadata.raw_plate_candidate && (
                  <div style={{ fontSize: "12px", color: "#475569" }} className="mono">
                    Raw OCR candidate: {result.anpr_signal.metadata.raw_plate_candidate} (
                    {result.anpr_signal.metadata.reason})
                  </div>
                )}
                {result.risk_event && (
                  <>
                    <div style={{ fontSize: "12px", fontWeight: 600, color: "#1e3a8a" }}>
                      {result.risk_event.recommended_action}
                    </div>
                    <button
                      type="button"
                      className="btn btn-primary"
                      onClick={() => onPassSubmitted(result.risk_event!.event_id)}
                    >
                      Open Created Alert in Officer Queue
                    </button>
                  </>
                )}
              </div>
            )}
          </div>
        </section>
      </div>
    </div>
  );
}
