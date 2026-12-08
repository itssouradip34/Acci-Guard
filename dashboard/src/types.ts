export type RiskLevel = "low" | "medium" | "high";
export type AlertStatus = "pending" | "confirmed" | "dismissed";
export type OfficerRole = "traffic_officer" | "rto_inspector" | "supervisor" | "auditor";

export interface AuthenticatedUser {
  user_id: string;
  display_name: string;
  role: OfficerRole;
  badge_number: string;
}

export interface VehicleProfile {
  plate: string;
  category: string;
  permitted_gvw_kg: number;
  registration_year: number;
  fitness_valid: boolean;
  puc_valid: boolean;
  insurance_valid: boolean;
  prior_verified_violations: number;
  last_inspection_date?: string | null;
  axle_count: number;
}

export interface SignalSummary {
  module: string;
  finding: string;
  score: number;
  confidence: number;
  weight: number;
  evidence_uri?: string | null;
  metadata: Record<string, unknown>;
}

export interface RiskEvent {
  event_id: string;
  pass_id: string;
  timestamp: string;
  site_id: string;
  vehicle: {
    plate: string;
    plate_confidence: number;
    category: string;
    plate_masked?: string | null;
    plate_hash?: string | null;
  };
  vehicle_profile?: VehicleProfile | null;
  signals: SignalSummary[];
  missing_modules: string[];
  risk_level: RiskLevel;
  risk_score: number;
  overall_confidence: number;
  explanation: string[];
  recommended_action: string;
  requires_human_review: true;
  status: AlertStatus;
}

export interface OfficerAction {
  action_id: string;
  event_id: string;
  officer_id: string;
  officer_role: OfficerRole;
  decision: "confirmed" | "dismissed" | "note_only";
  note: string;
  inspection_outcome?: string | null;
  created_at: string;
}

export interface SiteInfo {
  site_id: string;
  name: string;
  corridor: string;
  latitude: number;
  longitude: number;
  protected_segment: string;
  active_phase: number;
  sensors: {
    anpr_camera_id: string;
    thermal_camera_id: string;
    wim_sensor_id: string;
  };
  total_passes: number;
  high_risk_count: number;
  medium_risk_count: number;
  pending_count: number;
}

export interface EvalSummary {
  total_alerts: number;
  pending: number;
  confirmed: number;
  dismissed: number;
  live_precision_proxy: number | null;
  baseline_eval_report: {
    sample_count: number;
    overall_risk_engine: {
      precision: number;
      recall: number;
      f1: number;
      false_alarm_rate: number;
    };
    modules: Record<
      string,
      { precision: number; recall: number; f1: number; false_alarm_rate: number }
    >;
  } | null;
}

export interface AuditLogEntry {
  audit_id: string;
  actor_id: string;
  actor_role: string;
  action: string;
  target_type: string;
  target_id?: string | null;
  details: Record<string, unknown>;
  hmac_signature: string;
  created_at: string;
}
