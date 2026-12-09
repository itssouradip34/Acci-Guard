export type RiskLevel = "low" | "medium" | "high";
export type AlertStatus = "flagged" | "pending_review" | "pending" | "confirmed" | "dismissed";
export type OfficerDecision = "pending_review" | "confirmed" | "dismissed" | "note_only";
export type OfficerRole = "traffic_officer" | "rto_inspector" | "supervisor" | "auditor" | "admin";
export type RoadContextType = "straight" | "normal_bend" | "sharp_bend" | "bridge";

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
  model_version?: string | null;
  metadata: Record<string, unknown>;
}

export interface EvidenceArtifact {
  evidence_id: string;
  event_id: string;
  signal_id?: string | null;
  site_id: string;
  module: string;
  media_type: "anpr_crop" | "thermal_frame" | "context_image" | "video_clip" | "audio_clip";
  bucket: string;
  object_key: string;
  content_type: string;
  size_bytes: number;
  sha256: string;
  expires_at: string;
  created_at: string;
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
  reason_codes: string[];
  recommended_action: string;
  ruleset_version: string;
  calibrated: boolean;
  road_context_type: RoadContextType;
  applied_thresholds: Record<string, unknown>;
  is_synthetic: boolean;
  evidence: EvidenceArtifact[];
  requires_human_review: true;
  status: AlertStatus;
}

export interface OfficerAction {
  action_id: string;
  event_id: string;
  officer_id: string;
  officer_role: OfficerRole;
  decision: OfficerDecision;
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
    visible_camera_id?: string;
  };
  road_context?: {
    context_type?: RoadContextType;
    speed_limit_kmh?: number;
    lane_count?: number;
    approach_gradient_pct?: number;
  };
  body_zones?: string[];
  homography_calibration?: {
    calibration_id?: string;
    calibrated?: boolean;
    visible_resolution?: [number, number];
    thermal_resolution?: [number, number];
    matrix_3x3?: number[][];
  } | null;
  total_passes: number;
  unflagged_passes?: number;
  flagged_passes?: number;
  high_risk_count: number;
  medium_risk_count: number;
  pending_count: number;
}

export interface PassCounterAnalytics {
  passes_per_site: Array<{
    site_id: string;
    total_screened: number;
    flagged_count: number;
    unflagged_count: number;
  }>;
  passes_per_site_hour: Array<{
    site_id: string;
    bucket_hour: string;
    total_screened: number;
    flagged_count: number;
    unflagged_count: number;
  }>;
  score_distribution: Array<{
    bucket: string;
    count: number;
  }>;
}

export interface EvalSummary {
  total_alerts: number;
  flagged?: number;
  pending_review?: number;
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
