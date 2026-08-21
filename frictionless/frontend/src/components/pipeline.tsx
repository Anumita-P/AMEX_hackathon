import { useRef, useState } from "react";
import { CheckCircle2, X, Zap } from "lucide-react";
import { fmtINR, pct } from "../api";
import { getSession } from "../auth";

const STAGES = [
  ["classification", "Categorise", "Understand the dispute"],
  ["network_mapping", "Network code", "Map to the network reason code"],
  ["evidence_mapping", "Requirements", "What this type of dispute needs"],
  ["evidence_collection", "Gather evidence", "Collect what's available"],
  ["image_analysis", "Review images", "Verify the product and any damage"],
  ["evidence_scoring", "Weigh evidence", "Grade each item's strength"],
  ["integrity", "Consistency checks", "Advisory checks — never a denial"],
  ["decision", "Decision", "Balance the evidence fairly"],
  ["explanation", "Explain", "Plain-language reasons"],
  ["action", "Outcome", "Approve, deny, request, or escalate"],
] as const;

/* SSE hook — unchanged behaviour: real backend stage events drive the UI. */
export function usePipeline() {
  const [open, setOpen] = useState(false);
  const [running, setRunning] = useState(false);
  const [events, setEvents] = useState<Record<string, any>>({});
  const [current, setCurrent] = useState(-1);
  const [complete, setComplete] = useState<any>(null);
  const [error, setError] = useState<string | null>(null);
  const esRef = useRef<EventSource | null>(null);

  const run = (caseId: string) => {
    setEvents({}); setCurrent(-1); setComplete(null); setError(null);
    setOpen(true); setRunning(true);
    // EventSource cannot send headers, so the session token rides as a query
    // param; the backend validates it exactly like the Authorization header.
    const tok = getSession()?.token;
    const url = `/api/cases/${caseId}/resolve/stream` +
      (tok ? `?access_token=${encodeURIComponent(tok)}` : "");
    const es = new EventSource(url);
    esRef.current = es;
    es.addEventListener("stage", (m: any) => {
      const ev = JSON.parse(m.data);
      setEvents(prev => ({ ...prev, [ev.stage]: ev }));
      setCurrent(ev.seq - 1);
    });
    es.addEventListener("complete", (m: any) => {
      try { setComplete(JSON.parse(m.data)); } catch { setComplete({}); }
      setRunning(false);
      es.close();
    });
    es.addEventListener("error", () => {
      if (es.readyState === EventSource.CLOSED) return;
      setError("The live resolution stream was interrupted. Please try again.");
      setRunning(false);
      es.close();
    });
  };

  const close = () => {
    esRef.current?.close();
    setOpen(false); setRunning(false);
  };
  return { open, running, events, current, complete, error, run, close };
}

export function PipelineOverlay({ pipe, onClosed }: { pipe: ReturnType<typeof usePipeline>; onClosed?: () => void }) {
  if (!pipe.open) return null;
  const verdict = pipe.complete;
  return (
    <div className="pipeline-overlay">
      <div className="pipeline-panel">
        <div className="pp-head">
          <h2><Zap size={15} color="#7cc4f5" /> Reviewing this dispute</h2>
          <button className="btn btn-sm" style={{ background: "transparent", color: "#8b93e8", borderColor: "var(--navy-800)" }}
                  onClick={() => { pipe.close(); onClosed?.(); }}>
            <X size={12} /> Close
          </button>
        </div>
        <div className="pp-sub">Working through the evidence step by step{pipe.running ? "…" : "."}</div>
        {STAGES.map(([key, title, sub], i) => {
          const ev = pipe.events[key];
          const done = !!ev;
          const isCurrent = pipe.current === i && !done;
          return (
            <div className={`stage ${done ? "done" : isCurrent ? "running" : ""}`} key={key}>
              <div className="stage-num">
                {done ? <CheckCircle2 size={13} /> : String(i + 1).padStart(2, "0")}
              </div>
              <div style={{ minWidth: 0 }}>
                <div className="stage-title">{title}</div>
                <div className="stage-detail">{done ? ev.detail : sub}</div>
              </div>
              <div className="stage-side">
                {done ? <><span>complete</span><span>· {ev.elapsed_ms} ms</span></> : isCurrent ? "running…" : ""}
              </div>
            </div>
          );
        })}
        {pipe.error && <div className="notice warn mt">{pipe.error}</div>}
        {verdict && (
          <div className="verdict-banner">
            <h3>
              {verdict.action === "AUTO_APPROVE" && <>RESOLVED IN FAVOUR OF CARD MEMBER</>}
              {verdict.action === "AUTO_DENY" && <>RESOLVED IN FAVOUR OF THE MERCHANT</>}
              {verdict.action === "REPRESENT" && <>REPRESENTMENT SUPPORTED FOR THE MERCHANT</>}
              {verdict.action === "REQUEST_MORE_EVIDENCE" && <>MORE EVIDENCE REQUIRED</>}
              {verdict.action === "ESCALATE_TO_ANALYST" && <>ESCALATED TO A HUMAN ANALYST</>}
            </h3>
            <div className="v-sub">
              Score <b>{verdict.score >= 0 ? "+" : ""}{Number(verdict.score).toFixed(2)}</b>
              {"  ·  "}Confidence <b>{pct(verdict.confidence)}</b>
              {verdict.refund_amount != null && <>{"  ·  "}Refund <b>{fmtINR(verdict.refund_amount)}</b></>}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
