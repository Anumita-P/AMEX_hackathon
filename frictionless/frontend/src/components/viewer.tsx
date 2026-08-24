import { useState } from "react";
import { FileText, Image as ImageIcon, Table2, X, ZoomIn, ZoomOut, RotateCcw, ShieldCheck, ShieldAlert, Lock } from "lucide-react";
import { BandBadge } from "./shared";
import { api } from "../api";
import { getSession } from "../auth";
import { DocumentChecks, ReferenceMatches, RelevanceGate, RuleCitations } from "./intelligence";

/* Friendly document-type labels (no raw internal keys like "product_listing"). */
const KIND_LABEL: Record<string, string> = {
  image: "Photo",
  document: "Document",
  structured: "Structured record",
  upload: "Uploaded document",
};

function StructuredView({ data }: { data: any }) {
  if (!data || typeof data !== "object") return <div className="muted small">No structured data.</div>;
  return (
    <table className="table" style={{ fontSize: 12.5 }}>
      <thead><tr><th>Field</th><th>Value</th></tr></thead>
      <tbody>
        {Object.entries(data).map(([k, v]) => (
          <tr key={k} style={{ cursor: "default" }}>
            <td className="muted">{k}</td>
            <td style={{ fontWeight: 600 }}>{typeof v === "object" ? JSON.stringify(v) : String(v)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

export function EvidenceViewer({ ev, onClose }: { ev: any; onClose: () => void }) {
  const [zoom, setZoom] = useState(1);
  if (!ev) return null;
  const ai = ev.ai_analysis || ev.ai;
  // Presentation is scoped by role as well as data. All three parties can open
  // the same evidence item; they need different things from it.
  const role = (getSession()?.user.role || "analyst") as "analyst" | "merchant" | "card_member";
  const isImage = ev.kind === "image";
  const isDoc = ev.kind === "document";
  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="viewer" onClick={e => e.stopPropagation()}>
        <div className="viewer-stage">
          {isImage && ev.asset_path && (
            <img src={ev.asset_path} alt={ev.title} style={{ transform: `scale(${zoom})` }} />
          )}
          {isDoc && ev.asset_path && (
            <img src={ev.asset_path} alt={ev.title} style={{ transform: `scale(${zoom})`, background: "#fff" }} />
          )}
          {ai?.damage && role === "card_member" && ai.relevance?.usable !== false && (
            <div className="ai-box">
              <h4>What we found in your photo</h4>
              <div className="small" style={{ lineHeight: 1.6 }}>
                {ai.damage.damaged == null
                  ? "We could not tell from this photo whether the item is damaged, so a person is reviewing it."
                  : ai.damage.damaged
                    ? `We can see damage in this photo, assessed as ${ai.damage.severity}.`
                    : "We could not see damage in this photo."}
              </div>
            </div>
          )}

          {!ev.asset_path && ev.kind !== "upload" && (
            <div style={{ color: "#8a90d8", textAlign: "center", padding: 30 }}>
              <Table2 size={34} style={{ marginBottom: 8 }} />
              <div style={{ fontSize: 13 }}>Structured record — shown as a table</div>
            </div>
          )}
          {ev.kind === "upload" && (
            <div style={{ color: "#8a90d8", textAlign: "center", padding: 30 }}>
              <Lock size={34} style={{ marginBottom: 8 }} />
              <div style={{ fontSize: 13 }}>Protected document</div>
            </div>
          )}
          {ev.asset_path && (
            <div className="viewer-controls">
              <button onClick={() => setZoom(z => Math.min(3, z + 0.25))} title="Zoom in"><ZoomIn size={16} /></button>
              <button onClick={() => setZoom(z => Math.max(0.5, z - 0.25))} title="Zoom out"><ZoomOut size={16} /></button>
              <button onClick={() => setZoom(1)} title="Reset"><RotateCcw size={15} /></button>
            </div>
          )}
        </div>
        <div className="viewer-side">
          <div className="row spread">
            <div className="row" style={{ gap: 8 }}>
              {isImage ? <ImageIcon size={16} color="var(--electric)" /> : isDoc ? <FileText size={16} color="var(--electric)" /> : <Table2 size={16} color="var(--electric)" />}
              <h3>{ev.title}</h3>
            </div>
            <button className="btn btn-sm btn-ghost" onClick={onClose}><X size={13} /></button>
          </div>
          <div className="small muted mt-8">{KIND_LABEL[ev.kind] || "Document"}</div>
          {ev.kind !== "structured" && (
            <div className="badge tone-blue mt-8" style={{ display: "inline-flex" }}>
              <Lock size={10} />{" "}
              {ev.kind === "upload" ? "Protected receipt" : ev.kind === "image" ? "Protected photo" : "Protected document"} · Access controlled
            </div>
          )}
          <div className="mt">
            <div className="metric-row"><span className="m-k">Uploaded by</span>
              <span className="m-v" style={{ textTransform: "capitalize" }}>{(ev.source || "").replace(/_/g, " ")}</span></div>
            <div className="metric-row"><span className="m-k">Uploaded</span><span className="m-v mono">{(ev.acquired_at || "").slice(0, 10)}</span></div>
            <div className="metric-row"><span className="m-k">Verification</span>
              <span className="m-v">{ev.verified
                ? <span style={{ color: "var(--green) " }}><ShieldCheck size={13} style={{ verticalAlign: -2 }} /> Verified</span>
                : <span style={{ color: "var(--amber)" }}><ShieldAlert size={13} style={{ verticalAlign: -2 }} /> Unverified</span>}</span>
            </div>
            <div className="metric-row"><span className="m-k">Acquired</span><span className="m-v mono">{(ev.acquired_at || "").slice(0, 10)}</span></div>
            <div className="metric-row"><span className="m-k">Strength</span><span className="m-v mono">{ev.strength ?? "—"}</span></div>
            <div className="metric-row"><span className="m-k">Assessment</span><BandBadge band={ev.band} /></div>
          </div>

          {ai?.relevance && <RelevanceGate rel={ai.relevance} role={role} />}
          {ai?.document && <DocumentChecks doc={ai.document} role={role} />}
          {ai?.grounding && <ReferenceMatches grounding={ai.grounding} role={role} />}
          {ev.citations?.length > 0 && <RuleCitations citations={ev.citations} role={role} />}

          {ai && ai.damage && role !== "card_member" && (
            <div className="ai-box">
              <h4>Image analysis</h4>
              {ai.verification && role === "analyst" && (
                <>
                  <div className="section-label" style={{ marginTop: 2 }}>Product verification</div>
                  <div className="metric-row"><span className="m-k">Product match</span>
                    <span className="m-v" style={{ color: ai.verification.match ? "var(--green)" : "var(--red)" }}>
                      {ai.verification.match ? "✓ Match" : "✗ Mismatch"}
                    </span></div>
                  <div className="metric-row"><span className="m-k">Similarity</span><span className="m-v mono">{ai.verification.similarity}</span></div>
                  <div className="metric-row"><span className="m-k">Threshold</span><span className="m-v mono">{ai.verification.threshold}</span></div>
                  <div className="tiny muted mt-8">{ai.verification.reason}</div>
                  {ai.verification.instance_verified === null && (
                    <div className="tiny mt-8" style={{ color: "var(--amber)" }}>
                      Product <em>category</em> only. Model identity is not established from an
                      image — SKU or serial evidence settles that.
                    </div>
                  )}
                </>
              )}
              {ai.damage && (
                <>
                  <div className="section-label" style={{ marginTop: 12 }}>Damage assessment</div>
                  <div className="metric-row"><span className="m-k">Damaged</span>
                    <span className="m-v">{ai.damage.damaged == null ? "Inconclusive" : ai.damage.damaged ? "Yes" : "No"}</span></div>
                  <div className="metric-row"><span className="m-k">Severity</span>
                    <span className="m-v" style={{ textTransform: "uppercase" }}>{ai.damage.severity}</span></div>
                  <div className="metric-row"><span className="m-k">Confidence</span><span className="m-v mono">{ai.damage.confidence}</span></div>
                  <div className="tiny muted mt-8">“{ai.damage.description}”</div>
                </>
              )}
            </div>
          )}

          {ai?.damage && role === "card_member" && ai.relevance?.usable !== false && (
            <div className="ai-box">
              <h4>What we found in your photo</h4>
              <div className="small" style={{ lineHeight: 1.6 }}>
                {ai.damage.damaged == null
                  ? "We could not tell from this photo whether the item is damaged, so a person is reviewing it."
                  : ai.damage.damaged
                    ? `We can see damage in this photo, assessed as ${ai.damage.severity}.`
                    : "We could not see damage in this photo."}
              </div>
            </div>
          )}

          {!ev.asset_path && ev.kind !== "upload" && (
            <div className="ai-box"><h4>Structured record</h4><StructuredView data={ev.data} /></div>
          )}
          {ev.kind === "upload" && (
            <div className="ai-box" style={{ textAlign: "center", padding: 20 }}>
              <Lock size={20} style={{ margin: "0 auto 8px", color: "var(--electric)" }} />
              <div style={{ fontSize: 13.5, fontWeight: 650 }}>{ev.data?.original_filename || ev.title}</div>
              <div className="small muted mt-8">Protected receipt · Access controlled</div>
              <a className="btn btn-primary btn-sm mt" style={{ display: "inline-flex", marginTop: 10 }}
                 target="_blank" rel="noreferrer" href={api.reportUrl(`/api/evidence/${ev.id}/download`)}>
                View document
              </a>
              <div className="tiny muted mt-8">Only users with access to this dispute can open this file.</div>
            </div>
          )}
          {ev.access_history?.length > 0 && (
            <div className="mt">
              <div className="section-label">Access history</div>
              {ev.access_history.slice(-3).reverse().map((h: any, i: number) => (
                <div className="tiny muted" key={i} style={{ padding: "1px 0" }}>
                  {h.action === "evidence_downloaded" ? "Downloaded" : "Viewed"} by{" "}
                  {String(h.actor || "").replace(/_/g, " ")} · {(h.ts || "").slice(0, 10)}
                </div>
              ))}
            </div>
          )}
          {ev.data?.statement && (
            <div className="ai-box"><h4>Statement</h4><div className="small" style={{ lineHeight: 1.6 }}>{ev.data.statement}</div></div>
          )}
        </div>
      </div>
    </div>
  );
}
