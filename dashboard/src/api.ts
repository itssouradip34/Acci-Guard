import type {
  AlertStatus,
  AuditLogEntry,
  AuthenticatedUser,
  EvalSummary,
  OfficerAction,
  OfficerDecision,
  PassCounterAnalytics,
  RiskEvent,
  SiteInfo,
} from "./types";

const API_BASE = "";

async function request<T>(path: string, options: RequestInit = {}, token?: string): Promise<T> {
  const headers: Record<string, string> = {
    "Content-Type": "application/json",
    ...(options.headers as Record<string, string> | undefined),
  };
  if (token) {
    headers["Authorization"] = `Bearer ${token}`;
  }
  const res = await fetch(`${API_BASE}${path}`, { ...options, headers });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const data = await res.json();
      if (data?.detail) detail = String(data.detail);
    } catch {
      // ignore non-json error body
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

export async function login(
  username: string,
  password: string
): Promise<{ access_token: string; user: AuthenticatedUser }> {
  return request("/api/v1/auth/login", {
    method: "POST",
    body: JSON.stringify({ username, password }),
  });
}

export async function fetchAlerts(
  token: string,
  filters?: { status?: string; risk_level?: string; site_id?: string }
): Promise<RiskEvent[]> {
  const params = new URLSearchParams();
  if (filters?.status && filters.status !== "all") params.set("status", filters.status);
  if (filters?.risk_level && filters.risk_level !== "all") params.set("risk_level", filters.risk_level);
  if (filters?.site_id && filters.site_id !== "all") params.set("site_id", filters.site_id);
  const qs = params.toString();
  return request(`/api/v1/alerts${qs ? `?${qs}` : ""}`, {}, token);
}

export async function fetchAlertDetail(
  token: string,
  eventId: string
): Promise<{ alert: RiskEvent; actions: OfficerAction[] }> {
  return request(`/api/v1/alerts/${eventId}`, {}, token);
}

export async function submitOfficerAction(
  token: string,
  eventId: string,
  payload: {
    decision: OfficerDecision;
    note: string;
    inspection_outcome?: string;
  }
): Promise<{ alert: RiskEvent; action: OfficerAction }> {
  return request(
    `/api/v1/alerts/${eventId}/action`,
    {
      method: "POST",
      body: JSON.stringify(payload),
    },
    token
  );
}

export async function fetchSites(token: string): Promise<SiteInfo[]> {
  return request("/api/v1/sites", {}, token);
}

export async function fetchPassCounterAnalytics(token: string): Promise<PassCounterAnalytics> {
  return request("/api/v1/analytics/pass-counters", {}, token);
}

export async function fetchEvidenceBlobUrl(token: string, evidenceId: string): Promise<string> {
  const res = await fetch(`${API_BASE}/api/v1/evidence/${evidenceId}/content`, {
    headers: { Authorization: `Bearer ${token}` },
  });
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try {
      const data = await res.json();
      if (data?.detail) msg = String(data.detail);
    } catch {
      // ignore
    }
    throw new Error(msg);
  }
  const blob = await res.blob();
  return URL.createObjectURL(blob);
}

export async function fetchEvalSummary(token: string): Promise<EvalSummary> {
  return request("/api/v1/eval/summary", {}, token);
}

export async function fetchAuditLogs(token: string): Promise<AuditLogEntry[]> {
  return request("/api/v1/audit-logs", {}, token);
}

export async function simulatePilotPass(token: string): Promise<RiskEvent> {
  return request("/api/v1/demo/simulate-pass", { method: "POST" }, token);
}

export async function simulateFourSiteTraffic(token: string): Promise<{
  batch_tag: string;
  sites_covered: string[];
  submitted_count: number;
  processed_count: number;
}> {
  return request("/api/v1/demo/simulate-traffic", { method: "POST" }, token);
}

export interface WebcamScreenResponse {
  pass_id: string;
  image_width: number;
  image_height: number;
  anpr_signal: {
    finding: string;
    score: number;
    confidence: number;
    plate?: string | null;
    plate_confidence?: number | null;
    metadata: {
      detection_mode?: string;
      detected_boxes?: Array<{ bbox: number[]; confidence: number }>;
      raw_plate_candidate?: string | null;
      reason?: string;
      [key: string]: unknown;
    };
  };
  load_signal?: { finding: string; score: number; confidence: number } | null;
  thermal_signal?: { finding: string; score: number; confidence: number } | null;
  risk_event?: RiskEvent | null;
}

export async function screenCameraImage(
  token: string,
  payload: {
    image_base64: string;
    ocr_full_frame_fallback: boolean;
    submit_pass: boolean;
    measured_gvw_kg?: number;
    speed_kmh: number;
    left_wheel_temp_c?: number;
    right_wheel_temp_c?: number;
    ambient_temp_c: number;
    recent_braking: boolean;
  }
): Promise<WebcamScreenResponse> {
  return request(
    "/api/v1/anpr/screen-image",
    {
      method: "POST",
      body: JSON.stringify(payload),
    },
    token
  );
}

export function formatAlertStatusLabel(status: AlertStatus): string {
  if (status === "flagged") return "Flagged";
  if (status === "pending_review") return "Pending Review";
  if (status === "confirmed") return "Confirmed";
  if (status === "dismissed") return "Dismissed";
  return "Pending Review";
}
