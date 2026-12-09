import React, { useCallback, useEffect, useState } from "react";
import {
  AlertTriangle,
  Camera,
  CheckCircle2,
  ClipboardCheck,
  FileText,
  LogOut,
  MapPin,
  PlusCircle,
  RefreshCw,
  Shield,
  XCircle,
} from "lucide-react";
import {
  fetchAlertDetail,
  fetchAlerts,
  fetchAuditLogs,
  fetchEvalSummary,
  fetchPassCounterAnalytics,
  fetchSites,
  formatAlertStatusLabel,
  login,
  simulateFourSiteTraffic,
  submitOfficerAction,
} from "./api";
import { AnalyticsCharts } from "./components/AnalyticsCharts";
import { CorridorMap } from "./components/CorridorMap";
import { EvidenceViewer } from "./components/EvidenceViewer";
import { LiveCameraTest } from "./components/LiveCameraTest";
import type {
  AuditLogEntry,
  AuthenticatedUser,
  EvalSummary,
  OfficerAction,
  OfficerDecision,
  PassCounterAnalytics,
  RiskEvent,
  SiteInfo,
} from "./types";

type ActiveTab = "queue" | "camera" | "map" | "eval";

const PILOT_DEMO_ACCOUNTS = [
  { label: "Traffic Officer", user: "officer_kol_01", pass: "KrsipOfficer@2026" },
  { label: "RTO Inspector", user: "rto_wb_01", pass: "KrsipRto@2026" },
  { label: "Supervisor HQ", user: "supervisor_hq", pass: "KrsipSuper@2026" },
  { label: "Auditor (Masked)", user: "auditor_01", pass: "KrsipAudit@2026" },
];

function riskBadgeClass(level: string): string {
  if (level === "high") return "badge badge-high";
  if (level === "medium") return "badge badge-medium";
  return "badge badge-low";
}

function statusBadgeClass(status: string): string {
  if (status === "confirmed") return "badge badge-confirmed";
  if (status === "dismissed") return "badge badge-dismissed";
  if (status === "flagged") return "badge badge-flagged";
  return "badge badge-pending";
}

function isStubEvent(ev: RiskEvent): boolean {
  return ev.signals.some(
    (s) => s.model_version === "stub" || s.metadata?.stub === true
  );
}

function isUncalibratedEvent(ev: RiskEvent): boolean {
  const thCal = (ev.applied_thresholds as { calibrated?: boolean })?.calibrated;
  return ev.calibrated === false || thCal === false || thCal === undefined;
}

export function App() {
  const [token, setToken] = useState<string>(() => localStorage.getItem("krsip_token") || "");
  const [user, setUser] = useState<AuthenticatedUser | null>(() => {
    const raw = localStorage.getItem("krsip_user");
    return raw ? (JSON.parse(raw) as AuthenticatedUser) : null;
  });

  const [username, setUsername] = useState("officer_kol_01");
  const [password, setPassword] = useState("KrsipOfficer@2026");
  const [authError, setAuthError] = useState("");
  const [authBusy, setAuthBusy] = useState(false);

  const [activeTab, setActiveTab] = useState<ActiveTab>("queue");
  const [alerts, setAlerts] = useState<RiskEvent[]>([]);
  const [selectedEventId, setSelectedEventId] = useState<string | null>(null);
  const [selectedDetail, setSelectedDetail] = useState<{
    alert: RiskEvent;
    actions: OfficerAction[];
  } | null>(null);

  const [statusFilter, setStatusFilter] = useState<string>("all");
  const [riskFilter, setRiskFilter] = useState<string>("all");
  const [siteFilter, setSiteFilter] = useState<string>("all");
  const [sites, setSites] = useState<SiteInfo[]>([]);
  const [analytics, setAnalytics] = useState<PassCounterAnalytics | null>(null);
  const [evalSummary, setEvalSummary] = useState<EvalSummary | null>(null);
  const [auditLogs, setAuditLogs] = useState<AuditLogEntry[]>([]);

  const [noteInput, setNoteInput] = useState("");
  const [outcomeInput, setOutcomeInput] = useState("");
  const [actionBusy, setActionBusy] = useState(false);
  const [bannerError, setBannerError] = useState("");

  const handleLogout = useCallback(() => {
    localStorage.removeItem("krsip_token");
    localStorage.removeItem("krsip_user");
    setToken("");
    setUser(null);
    setAlerts([]);
    setSelectedDetail(null);
  }, []);

  const loadWorkspaceData = useCallback(async () => {
    if (!token) return;
    try {
      setBannerError("");
      const [alertList, siteList, summary, counterAnalytics] = await Promise.all([
        fetchAlerts(token, { status: statusFilter, risk_level: riskFilter, site_id: siteFilter }),
        fetchSites(token),
        fetchEvalSummary(token),
        fetchPassCounterAnalytics(token),
      ]);
      setAlerts(alertList);
      setSites(siteList);
      setEvalSummary(summary);
      setAnalytics(counterAnalytics);
      if (user && (user.role === "supervisor" || user.role === "auditor")) {
        const logs = await fetchAuditLogs(token);
        setAuditLogs(logs);
      } else {
        setAuditLogs([]);
      }
      if (alertList.length > 0) {
        setSelectedEventId((prev) =>
          prev && alertList.some((a) => a.event_id === prev) ? prev : alertList[0].event_id
        );
      } else {
        setSelectedEventId(null);
        setSelectedDetail(null);
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Failed to load data";
      if (msg.toLowerCase().includes("token") || msg.includes("401")) {
        handleLogout();
      } else {
        setBannerError(msg);
      }
    }
  }, [token, statusFilter, riskFilter, siteFilter, user, handleLogout]);

  useEffect(() => {
    void loadWorkspaceData();
  }, [loadWorkspaceData]);

  useEffect(() => {
    if (!token || !selectedEventId) return;
    let cancelled = false;
    fetchAlertDetail(token, selectedEventId)
      .then((detail) => {
        if (!cancelled) setSelectedDetail(detail);
      })
      .catch((err) => {
        if (!cancelled) setBannerError(err instanceof Error ? err.message : "Failed to load alert detail");
      });
    return () => {
      cancelled = true;
    };
  }, [token, selectedEventId]);

  const handleLoginSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setAuthBusy(true);
    setAuthError("");
    try {
      const res = await login(username, password);
      localStorage.setItem("krsip_token", res.access_token);
      localStorage.setItem("krsip_user", JSON.stringify(res.user));
      setToken(res.access_token);
      setUser(res.user);
    } catch (err) {
      setAuthError(err instanceof Error ? err.message : "Authentication failed");
    } finally {
      setAuthBusy(false);
    }
  };

  const handleDecision = async (decision: OfficerDecision) => {
    if (!token || !selectedDetail) return;
    setActionBusy(true);
    setBannerError("");
    try {
      await submitOfficerAction(token, selectedDetail.alert.event_id, {
        decision,
        note: noteInput.trim(),
        inspection_outcome: outcomeInput.trim() || undefined,
      });
      setNoteInput("");
      setOutcomeInput("");
      await loadWorkspaceData();
      const refreshed = await fetchAlertDetail(token, selectedDetail.alert.event_id);
      setSelectedDetail(refreshed);
    } catch (err) {
      setBannerError(err instanceof Error ? err.message : "Action failed");
    } finally {
      setActionBusy(false);
    }
  };

  const handleSimulateTraffic = async () => {
    if (!token) return;
    setActionBusy(true);
    setBannerError("");
    try {
      await simulateFourSiteTraffic(token);
      await loadWorkspaceData();
    } catch (err) {
      setBannerError(err instanceof Error ? err.message : "4-site simulation failed");
    } finally {
      setActionBusy(false);
    }
  };

  if (!token || !user) {
    return (
      <div style={{ minHeight: "100vh", display: "flex", flexDirection: "column" }}>
        <header className="masthead">
          <div className="masthead-brand">
            <Shield size={24} color="#eab308" />
            <div>
              <div className="masthead-title">
                KOLKATA ROAD SAFETY INTELLIGENCE PLATFORM (KRSIP)
              </div>
              <div className="masthead-subtitle">
                HEAVY-VEHICLE PRE-SCREENING &amp; OFFICER VERIFICATION PORTAL · PHASE 1 PILOT
              </div>
            </div>
          </div>
        </header>

        <main
          style={{
            flex: 1,
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            padding: "24px",
          }}
        >
          <div className="panel" style={{ width: "100%", maxWidth: "460px" }}>
            <div className="panel-header">
              <h1 className="panel-title">Authorised Officer Sign-In</h1>
              <span className="badge badge-pending">RBAC + Audit Logged</span>
            </div>
            <form onSubmit={handleLoginSubmit} style={{ padding: "20px", display: "grid", gap: "14px" }}>
              <div className="oversight-banner">
                <Shield size={16} />
                <span>
                  Advisory system only. Every referral requires human officer confirmation.
                </span>
              </div>

              <div>
                <label style={{ display: "block", fontWeight: 600, fontSize: "12px", marginBottom: "4px" }}>
                  Officer / Inspector ID
                </label>
                <input
                  type="text"
                  value={username}
                  onChange={(e) => setUsername(e.target.value)}
                  required
                  style={{
                    width: "100%",
                    padding: "8px 10px",
                    border: "1px solid #cbd5e1",
                    borderRadius: "4px",
                  }}
                />
              </div>

              <div>
                <label style={{ display: "block", fontWeight: 600, fontSize: "12px", marginBottom: "4px" }}>
                  Password
                </label>
                <input
                  type="password"
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  required
                  style={{
                    width: "100%",
                    padding: "8px 10px",
                    border: "1px solid #cbd5e1",
                    borderRadius: "4px",
                  }}
                />
              </div>

              {authError && (
                <div className="badge badge-high" style={{ padding: "8px 10px", textTransform: "none" }}>
                  {authError}
                </div>
              )}

              <button type="submit" className="btn btn-primary" disabled={authBusy} style={{ justifyContent: "center" }}>
                {authBusy ? "Verifying Credentials..." : "Sign In to Command Portal"}
              </button>

              <div style={{ borderTop: "1px solid #e2e8f0", paddingTop: "12px" }}>
                <div style={{ fontSize: "11px", fontWeight: 600, color: "#64748b", marginBottom: "8px" }}>
                  DEVELOPMENT PILOT ACCOUNTS (LOCAL DEMO ONLY)
                </div>
                <div style={{ display: "flex", flexWrap: "wrap", gap: "6px" }}>
                  {PILOT_DEMO_ACCOUNTS.map((acct) => (
                    <button
                      key={acct.user}
                      type="button"
                      className="btn btn-secondary"
                      style={{ fontSize: "11px", padding: "4px 8px" }}
                      onClick={() => {
                        setUsername(acct.user);
                        setPassword(acct.pass);
                      }}
                    >
                      {acct.label}
                    </button>
                  ))}
                </div>
              </div>
            </form>
          </div>
        </main>
      </div>
    );
  }

  const canReviewAlerts = user.role !== "auditor";
  const detailAlert = selectedDetail?.alert;

  return (
    <div style={{ minHeight: "100vh", display: "flex", flexDirection: "column" }}>
      <header className="masthead">
        <div className="masthead-brand">
          <Shield size={24} color="#eab308" />
          <div>
            <div className="masthead-title">
              KOLKATA ROAD SAFETY INTELLIGENCE PLATFORM (KRSIP)
            </div>
            <div className="masthead-subtitle">
              VIDYASAGAR SETU APPROACH SCREENING · HUMAN-IN-THE-LOOP COMMAND CONSOLE
            </div>
          </div>
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: "12px" }}>
          <div style={{ textAlign: "right" }}>
            <div style={{ fontSize: "13px", fontWeight: 600 }}>{user.display_name}</div>
            <div style={{ fontSize: "11px", color: "#cbd5e1" }} className="mono">
              {user.badge_number} · {user.role.toUpperCase()}
            </div>
          </div>
          <button
            type="button"
            className="btn"
            style={{ background: "#1e293b", color: "#f8fafc", borderColor: "#475569" }}
            onClick={handleLogout}
          >
            <LogOut size={14} /> Sign Out
          </button>
        </div>
      </header>

      <nav className="nav-bar">
        <div className="nav-tabs">
          <button
            type="button"
            className={`nav-tab ${activeTab === "queue" ? "active" : ""}`}
            onClick={() => setActiveTab("queue")}
          >
            <ClipboardCheck size={15} /> Alert Queue &amp; Review
          </button>
          <button
            type="button"
            className={`nav-tab ${activeTab === "camera" ? "active" : ""}`}
            onClick={() => setActiveTab("camera")}
          >
            <Camera size={15} /> Live Camera Test
          </button>
          <button
            type="button"
            className={`nav-tab ${activeTab === "map" ? "active" : ""}`}
            onClick={() => setActiveTab("map")}
          >
            <MapPin size={15} /> Sites Map &amp; Pass Analytics
          </button>
          <button
            type="button"
            className={`nav-tab ${activeTab === "eval" ? "active" : ""}`}
            onClick={() => setActiveTab("eval")}
          >
            <FileText size={15} /> Evaluation &amp; Audit Trail
          </button>
        </div>

        <div style={{ display: "flex", gap: "8px", padding: "8px 0" }}>
          {canReviewAlerts && (
            <button
              type="button"
              className="btn btn-primary"
              disabled={actionBusy}
              onClick={handleSimulateTraffic}
            >
              <PlusCircle size={14} /> Run 4-Site Simulator
            </button>
          )}
          <button type="button" className="btn btn-secondary" onClick={() => void loadWorkspaceData()}>
            <RefreshCw size={14} /> Refresh
          </button>
        </div>
      </nav>

      <main className="container">
        {bannerError && (
          <div
            className="badge badge-high"
            style={{ width: "100%", padding: "10px 14px", marginBottom: "14px", textTransform: "none" }}
          >
            <AlertTriangle size={15} /> {bannerError}
          </div>
        )}

        <section className="kpi-grid">
          <div className="kpi-card">
            <div className="kpi-label">Screened Vehicle Passes</div>
            <div className="kpi-value mono">{evalSummary?.total_alerts ?? alerts.length}</div>
          </div>
          <div className="kpi-card">
            <div className="kpi-label">Pending Officer Review</div>
            <div className="kpi-value mono">{evalSummary?.pending ?? 0}</div>
          </div>
          <div className="kpi-card">
            <div className="kpi-label">Confirmed Referrals</div>
            <div className="kpi-value mono" style={{ color: "#1e3a8a" }}>
              {evalSummary?.confirmed ?? 0}
            </div>
          </div>
          <div className="kpi-card">
            <div className="kpi-label">Officer Precision Proxy</div>
            <div className="kpi-value mono">
              {evalSummary?.live_precision_proxy !== null && evalSummary?.live_precision_proxy !== undefined
                ? `${Math.round(evalSummary.live_precision_proxy * 100)}%`
                : "Awaiting Reviews"}
            </div>
          </div>
        </section>

        {activeTab === "queue" && (
          <div className="split-workspace">
            <section className="panel">
              <div className="panel-header">
                <h2 className="panel-title">Prioritised Alert Queue ({alerts.length})</h2>
              </div>
              <div
                style={{
                  padding: "10px 12px",
                  borderBottom: "1px solid #e2e8f0",
                  display: "grid",
                  gridTemplateColumns: "1fr 1fr",
                  gap: "8px",
                  background: "#f8fafc",
                }}
              >
                <select
                  aria-label="Filter by screening site"
                  value={siteFilter}
                  onChange={(e) => setSiteFilter(e.target.value)}
                  style={{
                    gridColumn: "1 / -1",
                    padding: "6px 8px",
                    border: "1px solid #cbd5e1",
                    borderRadius: "4px",
                  }}
                >
                  <option value="all">All Screening Sites (4 Road Contexts)</option>
                  {sites.map((s) => (
                    <option key={s.site_id} value={s.site_id}>
                      {s.site_id} ({(s.road_context?.context_type || "bridge").replace(/_/g, " ")})
                    </option>
                  ))}
                </select>
                <select
                  aria-label="Filter by risk level"
                  value={riskFilter}
                  onChange={(e) => setRiskFilter(e.target.value)}
                  style={{ padding: "6px 8px", border: "1px solid #cbd5e1", borderRadius: "4px" }}
                >
                  <option value="all">All Risk Levels</option>
                  <option value="high">High Risk</option>
                  <option value="medium">Medium Risk</option>
                  <option value="low">Low Risk</option>
                </select>
                <select
                  aria-label="Filter by review status"
                  value={statusFilter}
                  onChange={(e) => setStatusFilter(e.target.value)}
                  style={{ padding: "6px 8px", border: "1px solid #cbd5e1", borderRadius: "4px" }}
                >
                  <option value="all">All Statuses</option>
                  <option value="flagged">Flagged</option>
                  <option value="pending_review">Pending Review</option>
                  <option value="confirmed">Confirmed</option>
                  <option value="dismissed">Dismissed</option>
                </select>
              </div>

              <div className="queue-list">
                {alerts.map((item) => (
                  <button
                    key={item.event_id}
                    type="button"
                    className={`queue-item ${item.event_id === selectedEventId ? "selected" : ""}`}
                    onClick={() => setSelectedEventId(item.event_id)}
                  >
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                      <span className="mono" style={{ fontWeight: 700, fontSize: "15px" }}>
                        {item.vehicle.plate}
                      </span>
                      <span className={riskBadgeClass(item.risk_level)}>
                        {item.risk_level} · {item.risk_score.toFixed(2)}
                      </span>
                    </div>
                    <div
                      style={{
                        display: "flex",
                        justifyContent: "space-between",
                        marginTop: "6px",
                        fontSize: "12px",
                        color: "#475569",
                      }}
                    >
                      <span className="mono">
                        {item.site_id} · {item.road_context_type.replace(/_/g, " ")}
                      </span>
                      <span className={statusBadgeClass(item.status)}>
                        {formatAlertStatusLabel(item.status)}
                      </span>
                    </div>
                    <div style={{ display: "flex", gap: "4px", flexWrap: "wrap", marginTop: "6px" }}>
                      {isStubEvent(item) && <span className="badge badge-pending">Stub</span>}
                      {item.is_synthetic && <span className="badge badge-pending">Synthetic</span>}
                      {isUncalibratedEvent(item) && (
                        <span className="badge badge-medium">Uncalibrated Rules</span>
                      )}
                    </div>
                    <div style={{ marginTop: "6px", fontSize: "11px", color: "#64748b" }} className="mono">
                      Pass {item.pass_id} · Conf {(item.overall_confidence * 100).toFixed(0)}% · {item.ruleset_version}
                      {item.missing_modules.length > 0
                        ? ` · Missing: ${item.missing_modules.join(", ")}`
                        : ""}
                    </div>
                  </button>
                ))}
                {alerts.length === 0 && (
                  <div style={{ padding: "24px", textAlign: "center", color: "#64748b" }}>
                    No alerts match current filters.
                  </div>
                )}
              </div>
            </section>

            <section className="panel">
              {!detailAlert ? (
                <div style={{ padding: "32px", textAlign: "center", color: "#64748b" }}>
                  Select a vehicle screening pass from the queue to inspect signals and record officer verification.
                </div>
              ) : (
                <div style={{ padding: "18px", display: "grid", gap: "16px" }}>
                  <div
                    style={{
                      display: "flex",
                      justifyContent: "space-between",
                      alignItems: "flex-start",
                      flexWrap: "wrap",
                      gap: "12px",
                      borderBottom: "1px solid #e2e8f0",
                      paddingBottom: "14px",
                    }}
                  >
                    <div>
                      <div style={{ display: "flex", alignItems: "center", gap: "10px" }}>
                        <span className="mono" style={{ fontSize: "22px", fontWeight: 800 }}>
                          {detailAlert.vehicle.plate}
                        </span>
                        <span className={riskBadgeClass(detailAlert.risk_level)}>
                          {detailAlert.risk_level} risk ({detailAlert.risk_score.toFixed(2)})
                        </span>
                        <span className={statusBadgeClass(detailAlert.status)}>
                          {formatAlertStatusLabel(detailAlert.status)}
                        </span>
                      </div>
                      <div style={{ display: "flex", gap: "6px", flexWrap: "wrap", marginTop: "8px" }}>
                        <span className="badge badge-confirmed">
                          Road Context: {detailAlert.road_context_type.replace(/_/g, " ")}
                        </span>
                        <span className="badge badge-pending">
                          Ruleset: {detailAlert.ruleset_version}
                        </span>
                        {isStubEvent(detailAlert) && (
                          <span className="badge badge-medium">Stub Output</span>
                        )}
                        {detailAlert.is_synthetic && (
                          <span className="badge badge-medium">Synthetic Data</span>
                        )}
                        {isUncalibratedEvent(detailAlert) && (
                          <span className="badge badge-high">Uncalibrated Rules</span>
                        )}
                      </div>
                      <div style={{ fontSize: "12px", color: "#475569", marginTop: "6px" }}>
                        Site: <strong className="mono">{detailAlert.site_id}</strong> · Category:{" "}
                        <strong>{detailAlert.vehicle.category.replace(/_/g, " ")}</strong> · Plate
                        Confidence:{" "}
                        <span className="mono">
                          {(detailAlert.vehicle.plate_confidence * 100).toFixed(0)}%
                        </span>{" "}
                        · Overall Confidence:{" "}
                        <span className="mono">
                          {(detailAlert.overall_confidence * 100).toFixed(0)}%
                        </span>
                      </div>
                    </div>
                    <div className="mono" style={{ fontSize: "11px", color: "#64748b", textAlign: "right" }}>
                      <div>Event: {detailAlert.event_id}</div>
                      <div>{new Date(detailAlert.timestamp).toLocaleString()}</div>
                    </div>
                  </div>

                  {/* Review State Stepper: Flagged -> Pending Review -> Confirmed / Dismissed */}
                  <div
                    style={{
                      display: "flex",
                      alignItems: "center",
                      gap: "8px",
                      fontSize: "11px",
                      background: "#f8fafc",
                      border: "1px solid #e2e8f0",
                      borderRadius: "4px",
                      padding: "8px 12px",
                    }}
                  >
                    <span style={{ fontWeight: 700, color: "#475569" }}>WORKFLOW:</span>
                    <span className={`badge ${detailAlert.status === "flagged" ? "badge-flagged" : "badge-pending"}`}>
                      1. Flagged
                    </span>
                    <span>→</span>
                    <span
                      className={`badge ${
                        detailAlert.status === "pending_review" || detailAlert.status === "pending"
                          ? "badge-confirmed"
                          : "badge-pending"
                      }`}
                    >
                      2. Pending Review
                    </span>
                    <span>→</span>
                    <span
                      className={`badge ${
                        detailAlert.status === "confirmed"
                          ? "badge-confirmed"
                          : detailAlert.status === "dismissed"
                          ? "badge-dismissed"
                          : "badge-pending"
                      }`}
                    >
                      3. Confirmed / Dismissed
                    </span>
                  </div>

                  <div className="oversight-banner">
                    <Shield size={16} />
                    <span>
                      Human Review Required (`requires_human_review = true`): {detailAlert.recommended_action}
                    </span>
                  </div>

                  {detailAlert.reason_codes && detailAlert.reason_codes.length > 0 && (
                    <div
                      style={{
                        border: "1px solid #e2e8f0",
                        borderRadius: "4px",
                        padding: "10px 12px",
                        background: "#f8fafc",
                      }}
                    >
                      <div style={{ fontSize: "11px", fontWeight: 700, color: "#475569", marginBottom: "6px" }}>
                        REASON CODES &amp; APPLIED CONTEXT THRESHOLDS ({detailAlert.ruleset_version})
                      </div>
                      <div style={{ display: "flex", gap: "6px", flexWrap: "wrap", marginBottom: "8px" }}>
                        {detailAlert.reason_codes.map((rc) => (
                          <span key={rc} className="badge badge-pending mono">
                            {rc}
                          </span>
                        ))}
                      </div>
                      <div className="mono" style={{ fontSize: "11px", color: "#334155" }}>
                        Context: <strong>{detailAlert.road_context_type}</strong> · Cutoffs:{" "}
                        {JSON.stringify(
                          (detailAlert.applied_thresholds as { risk_engine?: { risk_levels?: unknown } })
                            ?.risk_engine?.risk_levels ?? {}
                        )}{" "}
                        · Weights:{" "}
                        {JSON.stringify(
                          (detailAlert.applied_thresholds as { risk_engine?: { weights?: unknown } })
                            ?.risk_engine?.weights ?? {}
                        )}
                        {Array.isArray((detailAlert.applied_thresholds as { body_zones?: unknown })?.body_zones) && (
                          <div style={{ marginTop: "4px", color: "#475569" }}>
                            Configured Body Zones:{" "}
                            {((detailAlert.applied_thresholds as { body_zones: string[] }).body_zones).join(", ")}
                          </div>
                        )}
                      </div>
                    </div>
                  )}

                  {detailAlert.missing_modules.length > 0 && (
                    <div
                      className="badge badge-medium"
                      style={{ padding: "8px 12px", textTransform: "none", fontSize: "12px" }}
                    >
                      <AlertTriangle size={14} /> Incomplete screening: missing module(s){" "}
                      <span className="mono">{detailAlert.missing_modules.join(", ")}</span>. Confidence has
                      been penalised; missing sensors are not assumed normal.
                    </div>
                  )}

                  <div>
                    <h3 className="panel-title" style={{ marginBottom: "8px" }}>
                      Multimodal Signal Breakdown (Weighted Phase 1 Rules)
                    </h3>
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>Module</th>
                          <th>Finding</th>
                          <th>Score</th>
                          <th>Confidence</th>
                          <th>Weight</th>
                          <th>Key Measurements</th>
                        </tr>
                      </thead>
                      <tbody>
                        {detailAlert.signals.map((sig, i) => (
                          <tr key={`${sig.module}-${i}`}>
                            <td className="mono" style={{ fontWeight: 700 }}>
                              {sig.module.toUpperCase()}
                            </td>
                            <td className="mono">{sig.finding}</td>
                            <td className="mono">{sig.score.toFixed(2)}</td>
                            <td className="mono">{(sig.confidence * 100).toFixed(0)}%</td>
                            <td className="mono">{sig.weight.toFixed(2)}</td>
                            <td style={{ fontSize: "12px", color: "#334155" }} className="mono">
                              {sig.module === "load" && sig.metadata.measured_gvw_kg
                                ? `Measured: ${sig.metadata.measured_gvw_kg} kg / Permitted: ${sig.metadata.permitted_gvw_kg ?? "N/A"} kg (${sig.metadata.overload_margin_pct ?? 0}% margin @ ${sig.metadata.speed_kmh ?? "-"} km/h)`
                                : sig.module === "thermal_wheel" && sig.metadata.max_wheel_temp_c
                                ? `Peak: ${sig.metadata.max_wheel_temp_c}°C (Ambient: ${sig.metadata.ambient_temp_c}°C) | L-R Asym: ${sig.metadata.left_right_asymmetry_c ?? sig.metadata.max_left_right_delta_c}°C | Wheel vs Avg: ${sig.metadata.wheel_vs_vehicle_avg_c ?? "-"}°C${sig.metadata.registered_thermal_box ? ` | ROI: ${JSON.stringify(sig.metadata.registered_thermal_box)}` : ""}`
                                : sig.module === "thermal_body" && sig.metadata.zone_vs_ambient_c
                                ? `Hotspot: ${sig.metadata.hotspot_zone ?? "-"} (+${sig.metadata.max_zone_excess_above_ambient_c ?? "-"}°C) | Zone vs Ambient: ${JSON.stringify(sig.metadata.zone_vs_ambient_c)}`
                                : (sig.module === "visual_wheel" || sig.module === "visual_body") && sig.metadata.registered_thermal_box
                                ? `${sig.metadata.defects ? `Defects: ${JSON.stringify(sig.metadata.defects)} | ` : ""}${sig.metadata.affected_zone ? `Zone: ${sig.metadata.affected_zone} | ` : ""}Vis->IR ROI: ${JSON.stringify(sig.metadata.registered_thermal_box)} (${sig.metadata.calibration_id ?? "homography"})`
                                : JSON.stringify(sig.metadata)}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>

                  <div
                    style={{
                      display: "grid",
                      gridTemplateColumns: "1.2fr 1fr",
                      gap: "12px",
                    }}
                  >
                    <div
                      style={{
                        border: "1px solid #e2e8f0",
                        borderRadius: "4px",
                        padding: "12px",
                        background: "#f8fafc",
                      }}
                    >
                      <h4 className="panel-title" style={{ marginBottom: "8px" }}>
                        Explainability Trace
                      </h4>
                      <ul style={{ margin: 0, paddingLeft: "18px", fontSize: "12px", display: "grid", gap: "4px" }}>
                        {detailAlert.explanation.map((line, idx) => (
                          <li key={idx}>{line}</li>
                        ))}
                      </ul>
                    </div>

                    <div
                      style={{
                        border: "1px solid #e2e8f0",
                        borderRadius: "4px",
                        padding: "12px",
                        background: "#f8fafc",
                      }}
                    >
                      <h4 className="panel-title" style={{ marginBottom: "8px" }}>
                        Authorised Vehicle Profile (Mock VAHAN)
                      </h4>
                      {detailAlert.vehicle_profile ? (
                        <div style={{ fontSize: "12px", display: "grid", gap: "4px" }}>
                          <div>
                            Permitted GVW:{" "}
                            <strong className="mono">
                              {detailAlert.vehicle_profile.permitted_gvw_kg} kg
                            </strong>{" "}
                            ({detailAlert.vehicle_profile.axle_count} axles)
                          </div>
                          <div>
                            Reg Year: <strong className="mono">{detailAlert.vehicle_profile.registration_year}</strong>{" "}
                            · Prior Violations:{" "}
                            <strong className="mono">
                              {detailAlert.vehicle_profile.prior_verified_violations}
                            </strong>
                          </div>
                          <div style={{ display: "flex", gap: "6px", flexWrap: "wrap", marginTop: "4px" }}>
                            <span
                              className={`badge ${
                                detailAlert.vehicle_profile.fitness_valid ? "badge-low" : "badge-high"
                              }`}
                            >
                              Fitness: {detailAlert.vehicle_profile.fitness_valid ? "Valid" : "Expired"}
                            </span>
                            <span
                              className={`badge ${
                                detailAlert.vehicle_profile.puc_valid ? "badge-low" : "badge-high"
                              }`}
                            >
                              PUC: {detailAlert.vehicle_profile.puc_valid ? "Valid" : "Expired"}
                            </span>
                            <span
                              className={`badge ${
                                detailAlert.vehicle_profile.insurance_valid ? "badge-low" : "badge-high"
                              }`}
                            >
                              Insurance: {detailAlert.vehicle_profile.insurance_valid ? "Valid" : "Expired"}
                            </span>
                          </div>
                        </div>
                      ) : (
                        <div style={{ fontSize: "12px", color: "#92400e" }}>
                          No verified registry profile (unreadable plate or unregistered vehicle — manual check required).
                        </div>
                      )}
                    </div>
                  </div>

                  <EvidenceViewer token={token} evidence={detailAlert.evidence} />

                  <div style={{ borderTop: "1px solid #cbd5e1", paddingTop: "14px" }}>
                    <h4 className="panel-title" style={{ marginBottom: "10px" }}>
                      Officer Verification &amp; Feedback
                    </h4>
                    {!canReviewAlerts ? (
                      <div style={{ fontSize: "12px", color: "#64748b" }}>
                        Logged in with read-only <strong>AUDITOR</strong> role. Plates are masked and alert
                        decisions are disabled.
                      </div>
                    ) : (
                      <div style={{ display: "grid", gap: "10px" }}>
                        <div style={{ display: "grid", gridTemplateColumns: "1fr 220px", gap: "10px" }}>
                          <textarea
                            rows={2}
                            placeholder="Record field verification observation or reason for confirm/dismiss..."
                            value={noteInput}
                            onChange={(e) => setNoteInput(e.target.value)}
                            style={{
                              padding: "8px 10px",
                              border: "1px solid #cbd5e1",
                              borderRadius: "4px",
                              resize: "vertical",
                            }}
                          />
                          <select
                            aria-label="Physical inspection outcome"
                            value={outcomeInput}
                            onChange={(e) => setOutcomeInput(e.target.value)}
                            style={{
                              padding: "8px 10px",
                              border: "1px solid #cbd5e1",
                              borderRadius: "4px",
                              alignSelf: "start",
                            }}
                          >
                            <option value="">Inspection outcome (optional)</option>
                            <option value="overload_verified">Overload Verified</option>
                            <option value="brake_defect_confirmed">Brake Defect Confirmed</option>
                            <option value="compliance_expired">Fitness/Insurance Expired</option>
                            <option value="false_alarm_cleared">False Alarm / Cleared</option>
                          </select>
                        </div>

                        <div style={{ display: "flex", gap: "8px", flexWrap: "wrap" }}>
                          {detailAlert.status === "flagged" && (
                            <button
                              type="button"
                              className="btn btn-primary"
                              disabled={actionBusy}
                              onClick={() => void handleDecision("pending_review")}
                            >
                              Move to Pending Review
                            </button>
                          )}
                          <button
                            type="button"
                            className="btn btn-danger"
                            disabled={actionBusy}
                            onClick={() => void handleDecision("confirmed")}
                          >
                            <CheckCircle2 size={15} /> Confirm Referral
                          </button>
                          <button
                            type="button"
                            className="btn btn-secondary"
                            disabled={actionBusy}
                            onClick={() => void handleDecision("dismissed")}
                          >
                            <XCircle size={15} /> Dismiss Alert
                          </button>
                          <button
                            type="button"
                            className="btn btn-secondary"
                            disabled={actionBusy || !noteInput.trim()}
                            onClick={() => void handleDecision("note_only")}
                          >
                            Add Note Only
                          </button>
                        </div>
                      </div>
                    )}

                    {selectedDetail && selectedDetail.actions.length > 0 && (
                      <div style={{ marginTop: "12px" }}>
                        <div style={{ fontSize: "11px", fontWeight: 700, color: "#64748b", marginBottom: "6px" }}>
                          ACTION HISTORY ({selectedDetail.actions.length})
                        </div>
                        <table className="data-table">
                          <thead>
                            <tr>
                              <th>Timestamp</th>
                              <th>Officer</th>
                              <th>Decision</th>
                              <th>Outcome</th>
                              <th>Note</th>
                            </tr>
                          </thead>
                          <tbody>
                            {selectedDetail.actions.map((act) => (
                              <tr key={act.action_id}>
                                <td className="mono" style={{ fontSize: "11px" }}>
                                  {new Date(act.created_at).toLocaleString()}
                                </td>
                                <td className="mono">
                                  {act.officer_id} ({act.officer_role})
                                </td>
                                <td>
                                  <span className={statusBadgeClass(act.decision)}>{act.decision}</span>
                                </td>
                                <td className="mono">{act.inspection_outcome || "—"}</td>
                                <td>{act.note || "—"}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    )}
                  </div>
                </div>
              )}
            </section>
          </div>
        )}

        {activeTab === "camera" && (
          <LiveCameraTest
            token={token}
            canReviewAlerts={canReviewAlerts}
            onPassSubmitted={(eventId) => {
              void loadWorkspaceData().then(() => {
                setSelectedEventId(eventId);
                setActiveTab("queue");
              });
            }}
          />
        )}

        {activeTab === "map" && (
          <div style={{ display: "grid", gap: "16px" }}>
            <AnalyticsCharts analytics={analytics} />
            <CorridorMap sites={sites} />
          </div>
        )}

        {activeTab === "eval" && (
          <div style={{ display: "grid", gap: "16px" }}>
            <section className="panel">
              <div className="panel-header">
                <h2 className="panel-title">Phase 1 Baseline Synthetic Evaluation Metrics</h2>
                <span className="badge badge-confirmed">eval/reports/phase1_baseline_metrics.json</span>
              </div>
              <div style={{ padding: "14px 16px" }}>
                {evalSummary?.baseline_eval_report ? (
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Component</th>
                        <th>Precision</th>
                        <th>Recall</th>
                        <th>F1 Score</th>
                        <th>False Alarm Rate</th>
                      </tr>
                    </thead>
                    <tbody>
                      <tr>
                        <td>
                          <strong>Risk Engine (Overall)</strong>
                        </td>
                        <td className="mono">
                          {evalSummary.baseline_eval_report.overall_risk_engine.precision.toFixed(4)}
                        </td>
                        <td className="mono">
                          {evalSummary.baseline_eval_report.overall_risk_engine.recall.toFixed(4)}
                        </td>
                        <td className="mono">
                          {evalSummary.baseline_eval_report.overall_risk_engine.f1.toFixed(4)}
                        </td>
                        <td className="mono">
                          {evalSummary.baseline_eval_report.overall_risk_engine.false_alarm_rate.toFixed(4)}
                        </td>
                      </tr>
                      {Object.entries(evalSummary.baseline_eval_report.modules).map(([name, m]) => (
                        <tr key={name}>
                          <td>{name.replace(/_/g, " ")}</td>
                          <td className="mono">{m.precision.toFixed(4)}</td>
                          <td className="mono">{m.recall.toFixed(4)}</td>
                          <td className="mono">{m.f1.toFixed(4)}</td>
                          <td className="mono">{m.false_alarm_rate.toFixed(4)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                ) : (
                  <div style={{ color: "#64748b" }}>
                    Run <code>python -m eval.harness.run_eval</code> to generate baseline metrics.
                  </div>
                )}
              </div>
            </section>

            <section className="panel">
              <div className="panel-header">
                <h2 className="panel-title">Tamper-Evident Security &amp; Access Audit Log</h2>
                <span className="badge badge-pending">HMAC-SHA256 Signed</span>
              </div>
              <div style={{ padding: "14px 16px" }}>
                {user.role === "supervisor" || user.role === "auditor" ? (
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Time</th>
                        <th>Actor</th>
                        <th>Action</th>
                        <th>Target</th>
                        <th>HMAC Signature (prefix)</th>
                      </tr>
                    </thead>
                    <tbody>
                      {auditLogs.map((log) => (
                        <tr key={log.audit_id}>
                          <td className="mono" style={{ fontSize: "11px" }}>
                            {new Date(log.created_at).toLocaleString()}
                          </td>
                          <td className="mono">
                            {log.actor_id} ({log.actor_role})
                          </td>
                          <td className="mono">{log.action}</td>
                          <td className="mono">
                            {log.target_type} {log.target_id ? `· ${log.target_id.slice(0, 8)}` : ""}
                          </td>
                          <td className="mono" style={{ fontSize: "11px", color: "#475569" }}>
                            {log.hmac_signature.slice(0, 16)}…
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                ) : (
                  <div style={{ color: "#64748b" }}>
                    Audit logs are restricted to <strong>Supervisor</strong> and <strong>Auditor</strong> roles.
                  </div>
                )}
              </div>
            </section>
          </div>
        )}
      </main>
    </div>
  );
}

export default App;
