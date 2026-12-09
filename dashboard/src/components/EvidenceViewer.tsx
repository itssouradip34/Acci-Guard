import { useEffect, useState } from "react";
import { Clock, Eye, Image as ImageIcon } from "lucide-react";
import { fetchEvidenceBlobUrl } from "../api";
import type { EvidenceArtifact } from "../types";

interface EvidenceViewerProps {
  token: string;
  evidence: EvidenceArtifact[];
}

function formatRetentionRemaining(expiresIso: string): { label: string; expired: boolean } {
  const diffMs = new Date(expiresIso).getTime() - Date.now();
  if (diffMs <= 0) return { label: "Expired", expired: true };
  const hours = Math.floor(diffMs / 3_600_000);
  const days = Math.floor(hours / 24);
  if (days >= 1) {
    return { label: `${days}d ${hours % 24}h remaining`, expired: false };
  }
  return { label: `${hours}h remaining`, expired: false };
}

function EvidenceCard({ token, item }: { token: string; item: EvidenceArtifact }) {
  const [imgUrl, setImgUrl] = useState<string | null>(null);
  const [error, setError] = useState<string>("");

  const isDisplayableImage = item.content_type.startsWith("image/");
  const retention = formatRetentionRemaining(item.expires_at);

  useEffect(() => {
    if (!isDisplayableImage || retention.expired) return;
    let revoked = false;
    let activeUrl: string | null = null;
    fetchEvidenceBlobUrl(token, item.evidence_id)
      .then((url) => {
        if (revoked) {
          URL.revokeObjectURL(url);
          return;
        }
        activeUrl = url;
        setImgUrl(url);
      })
      .catch((err) => {
        if (!revoked) setError(err instanceof Error ? err.message : "Failed to load evidence");
      });

    return () => {
      revoked = true;
      if (activeUrl) URL.revokeObjectURL(activeUrl);
    };
  }, [token, item.evidence_id, isDisplayableImage, retention.expired]);

  return (
    <div
      style={{
        border: "1px solid #cbd5e1",
        borderRadius: "4px",
        background: "#ffffff",
        overflow: "hidden",
        display: "grid",
      }}
    >
      <div
        style={{
          padding: "8px 10px",
          background: "#f8fafc",
          borderBottom: "1px solid #e2e8f0",
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          gap: "8px",
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: "6px", fontSize: "12px", fontWeight: 700 }}>
          <ImageIcon size={14} color="#1e3a8a" />
          <span className="mono">{item.media_type.toUpperCase()}</span>
          <span className="badge badge-pending">{item.module}</span>
        </div>
        <span className={`badge ${retention.expired ? "badge-high" : "badge-confirmed"}`}>
          <Clock size={11} /> {retention.label}
        </span>
      </div>

      <div
        style={{
          background: "#f1f5f9",
          minHeight: "150px",
          display: "flex",
          alignItems: "center",
          justifyContent: "center",
          padding: "8px",
        }}
      >
        {retention.expired ? (
          <div style={{ fontSize: "12px", color: "#991b1b", textAlign: "center" }}>
            Artifact expired past retention limit ({new Date(item.expires_at).toLocaleString()}).
          </div>
        ) : error ? (
          <div style={{ fontSize: "12px", color: "#991b1b" }}>{error}</div>
        ) : imgUrl ? (
          <img
            src={imgUrl}
            alt={`Stored evidence ${item.media_type} for ${item.site_id}`}
            style={{
              maxWidth: "100%",
              maxHeight: "220px",
              borderRadius: "3px",
              border: "1px solid #cbd5e1",
            }}
          />
        ) : isDisplayableImage ? (
          <div style={{ fontSize: "12px", color: "#64748b", display: "flex", alignItems: "center", gap: "6px" }}>
            <Eye size={14} /> Loading audit-logged artifact…
          </div>
        ) : (
          <div className="mono" style={{ fontSize: "11px", color: "#475569" }}>
            {item.content_type} ({item.size_bytes} bytes)
          </div>
        )}
      </div>

      <div
        className="mono"
        style={{
          padding: "8px 10px",
          fontSize: "11px",
          color: "#475569",
          borderTop: "1px solid #e2e8f0",
          display: "grid",
          gap: "2px",
        }}
      >
        <div>Key: {item.object_key}</div>
        <div>
          SHA-256: {item.sha256.slice(0, 20)}… · {(item.size_bytes / 1024).toFixed(1)} KB
        </div>
        <div>
          Retention Expiry: <strong>{new Date(item.expires_at).toLocaleString()}</strong>
        </div>
      </div>
    </div>
  );
}

export function EvidenceViewer({ token, evidence }: EvidenceViewerProps) {
  return (
    <div style={{ borderTop: "1px solid #e2e8f0", paddingTop: "12px" }}>
      <h4 className="panel-title" style={{ marginBottom: "8px" }}>
        Stored Evidence &amp; Retention Expiry ({evidence.length})
      </h4>
      {evidence.length === 0 ? (
        <div
          style={{
            padding: "12px",
            background: "#f8fafc",
            border: "1px dashed #cbd5e1",
            borderRadius: "4px",
            fontSize: "12px",
            color: "#64748b",
          }}
        >
          No binary media stored for this signal-only alert (or evidence has been purged at TTL expiry).
        </div>
      ) : (
        <div
          style={{
            display: "grid",
            gridTemplateColumns: "repeat(auto-fit, minmax(260px, 1fr))",
            gap: "12px",
          }}
        >
          {evidence.map((ev) => (
            <EvidenceCard key={ev.evidence_id} token={token} item={ev} />
          ))}
        </div>
      )}
    </div>
  );
}
