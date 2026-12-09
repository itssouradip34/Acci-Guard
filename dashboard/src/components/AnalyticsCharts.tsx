import { BarChart3 } from "lucide-react";
import type { PassCounterAnalytics } from "../types";

interface AnalyticsChartsProps {
  analytics: PassCounterAnalytics | null;
}

export function AnalyticsCharts({ analytics }: AnalyticsChartsProps) {
  const siteTotals = analytics?.passes_per_site ?? [];
  const hourlyRows = analytics?.passes_per_site_hour ?? [];
  const scoreBins = analytics?.score_distribution ?? [
    { bucket: "0.0-0.2", count: 0 },
    { bucket: "0.2-0.4", count: 0 },
    { bucket: "0.4-0.6", count: 0 },
    { bucket: "0.6-0.8", count: 0 },
    { bucket: "0.8-1.0", count: 0 },
  ];

  const maxSiteCount = Math.max(1, ...siteTotals.map((s) => s.total_screened));
  const maxBinCount = Math.max(1, ...scoreBins.map((b) => b.count));

  // Aggregate total passes per hour across sites for compact timeline bar chart
  const hourMap = new Map<string, { total: number; flagged: number }>();
  for (const row of hourlyRows) {
    const cur = hourMap.get(row.bucket_hour) ?? { total: 0, flagged: 0 };
    cur.total += row.total_screened;
    cur.flagged += row.flagged_count;
    hourMap.set(row.bucket_hour, cur);
  }
  const hourBuckets = Array.from(hourMap.entries()).slice(-12);
  const maxHourTotal = Math.max(1, ...hourBuckets.map(([, v]) => v.total));

  return (
    <div style={{ display: "grid", gap: "16px" }}>
      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(auto-fit, minmax(360px, 1fr))",
          gap: "16px",
        }}
      >
        {/* Chart 1: Passes per Site */}
        <section className="panel">
          <div className="panel-header">
            <h3 className="panel-title" style={{ display: "flex", alignItems: "center", gap: "6px" }}>
              <BarChart3 size={15} /> Screened Passes per Site (Aggregate Counters)
            </h3>
            <span className="badge badge-pending">No Plates / No Media</span>
          </div>
          <div style={{ padding: "14px 16px", display: "grid", gap: "10px" }}>
            {siteTotals.length === 0 ? (
              <div style={{ fontSize: "12px", color: "#64748b" }}>
                No pass counter records yet. Run the 4-site simulator to populate hourly aggregates.
              </div>
            ) : (
              siteTotals.map((site) => {
                const flaggedPct = (site.flagged_count / maxSiteCount) * 100;
                const clearPct = (site.unflagged_count / maxSiteCount) * 100;
                return (
                  <div key={site.site_id} style={{ display: "grid", gap: "4px" }}>
                    <div
                      style={{
                        display: "flex",
                        justifyContent: "space-between",
                        fontSize: "12px",
                      }}
                    >
                      <span className="mono" style={{ fontWeight: 700 }}>
                        {site.site_id}
                      </span>
                      <span className="mono" style={{ color: "#475569" }}>
                        {site.total_screened} total ({site.flagged_count} flagged / {site.unflagged_count} clear)
                      </span>
                    </div>
                    <div
                      style={{
                        height: "14px",
                        background: "#e2e8f0",
                        borderRadius: "3px",
                        overflow: "hidden",
                        display: "flex",
                      }}
                    >
                      <div
                        style={{
                          width: `${flaggedPct}%`,
                          background: "#991b1b",
                        }}
                        title={`Flagged: ${site.flagged_count}`}
                      />
                      <div
                        style={{
                          width: `${clearPct}%`,
                          background: "#1e3a8a",
                        }}
                        title={`Unflagged: ${site.unflagged_count}`}
                      />
                    </div>
                  </div>
                );
              })
            )}
            <div style={{ display: "flex", gap: "14px", fontSize: "11px", color: "#475569", marginTop: "4px" }}>
              <span style={{ display: "inline-flex", alignItems: "center", gap: "5px" }}>
                <span style={{ width: 10, height: 10, background: "#991b1b", display: "inline-block" }} /> Flagged
              </span>
              <span style={{ display: "inline-flex", alignItems: "center", gap: "5px" }}>
                <span style={{ width: 10, height: 10, background: "#1e3a8a", display: "inline-block" }} /> Clear (Counter-Only)
              </span>
            </div>
          </div>
        </section>

        {/* Chart 2: Risk Score Distribution */}
        <section className="panel">
          <div className="panel-header">
            <h3 className="panel-title">Risk Score Distribution Histogram</h3>
            <span className="badge badge-pending">0.0 – 1.0 Bins</span>
          </div>
          <div style={{ padding: "14px 16px" }}>
            <svg viewBox="0 0 380 155" style={{ width: "100%", height: "165px", display: "block" }}>
              {scoreBins.map((b, idx) => {
                const barH = Math.round((b.count / maxBinCount) * 95);
                const x = 22 + idx * 70;
                const y = 115 - barH;
                const fill =
                  idx >= 3 ? "#991b1b" : idx === 2 ? "#b45309" : "#1e3a8a";
                return (
                  <g key={b.bucket}>
                    <rect x={x} y={y} width={44} height={Math.max(2, barH)} fill={fill} rx={2} />
                    <text
                      x={x + 22}
                      y={y - 6}
                      textAnchor="middle"
                      fontSize="11"
                      fontWeight="700"
                      fill="#0f172a"
                    >
                      {b.count}
                    </text>
                    <text
                      x={x + 22}
                      y={135}
                      textAnchor="middle"
                      fontSize="10"
                      fill="#475569"
                    >
                      {b.bucket}
                    </text>
                  </g>
                );
              })}
              <line x1="12" y1="117" x2="368" y2="117" stroke="#94a3b8" strokeWidth="1" />
            </svg>
          </div>
        </section>
      </div>

      {/* Chart 3: Passes per Site & Hour */}
      <section className="panel">
        <div className="panel-header">
          <h3 className="panel-title">Hourly Pass Breakdown per Site (UTC Hour Buckets)</h3>
          <span className="badge badge-pending">{hourlyRows.length} site-hour buckets</span>
        </div>
        <div style={{ padding: "12px 16px" }}>
          {hourBuckets.length > 0 && (
            <div style={{ display: "flex", gap: "8px", alignItems: "flex-end", height: "80px", marginBottom: "14px", borderBottom: "1px solid #cbd5e1", paddingBottom: "8px" }}>
              {hourBuckets.map(([hour, counts]) => {
                const hPx = Math.max(6, Math.round((counts.total / maxHourTotal) * 58));
                return (
                  <div
                    key={hour}
                    style={{ flex: 1, display: "flex", flexDirection: "column", alignItems: "center", gap: "4px" }}
                  >
                    <span className="mono" style={{ fontSize: "10px", fontWeight: 700 }}>
                      {counts.total}
                    </span>
                    <div
                      style={{
                        width: "100%",
                        maxWidth: "42px",
                        height: `${hPx}px`,
                        background: counts.flagged > 0 ? "#b45309" : "#1e3a8a",
                        borderRadius: "2px",
                      }}
                      title={`${hour}: ${counts.total} total, ${counts.flagged} flagged`}
                    />
                    <span className="mono" style={{ fontSize: "10px", color: "#64748b" }}>
                      {hour.slice(11, 16)}
                    </span>
                  </div>
                );
              })}
            </div>
          )}

          {hourlyRows.length > 0 ? (
            <table className="data-table">
              <thead>
                <tr>
                  <th>UTC Hour</th>
                  <th>Site ID</th>
                  <th>Total Passes</th>
                  <th>Flagged</th>
                  <th>Unflagged</th>
                </tr>
              </thead>
              <tbody>
                {hourlyRows.map((row) => (
                  <tr key={`${row.site_id}-${row.bucket_hour}`}>
                    <td className="mono">{row.bucket_hour}</td>
                    <td className="mono" style={{ fontWeight: 700 }}>
                      {row.site_id}
                    </td>
                    <td className="mono">{row.total_screened}</td>
                    <td className="mono" style={{ color: row.flagged_count > 0 ? "#991b1b" : "#475569" }}>
                      {row.flagged_count}
                    </td>
                    <td className="mono">{row.unflagged_count}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : (
            <div style={{ fontSize: "12px", color: "#64748b" }}>No hourly site counter buckets recorded yet.</div>
          )}
        </div>
      </section>
    </div>
  );
}
