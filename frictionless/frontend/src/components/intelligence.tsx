/* Evidence intelligence, rendered per role.

   The backend already scopes DATA by role (services/access.py). This scopes
   PRESENTATION: all three parties may look at the same evidence item, but they
   need different things from it and are entitled to different detail.

     card member  what happened to MY photo, and what to send instead.
                  Plain language, no model internals - a similarity score is
                  not useful to someone being asked for a better photograph.
     merchant     what THEY must supply and whether their own documents agree
                  with the record. Never the card member's assessment internals.
     analyst      everything, including the reference images the machine
                  matched against, so the reasoning can be checked rather than
                  trusted.

   Nothing here computes anything. Every value is rendered from the pipeline
   payload, so the screen cannot disagree with the decision. */
import { AlertTriangle, CheckCircle2, FileSearch, HelpCircle, ImageOff, Quote, ScanEye } from "lucide-react";

type Role = "analyst" | "merchant" | "card_member";

const PHOTO_TYPE_HELP: Record<string, string> = {
  label: "This looks like a photo of a label or barcode rather than the item itself.",
  catalogue: "This looks like a catalogue or product-listing image, not a photo of the item you received.",
  scene: "This looks like a photo of a parcel or a room rather than the item's condition.",
  screenshot: "This looks like a screenshot rather than a photograph of the item.",
};

const WHAT_TO_SEND =
  "Please send a clear, well-lit photo of the item itself showing the problem — " +
  "close enough to see the damage, with the whole item visible.";

/* ---------- Stage A2: was this photo usable as evidence? ---------- */
export function RelevanceGate({ rel, role }: { rel: any; role: Role }) {
  if (!rel) return null;
  const ok = rel.usable;

  if (role === "card_member") {
    if (ok) return null;                       // nothing useful to say when it worked
    return (
      <div className="ai-box" style={{ borderLeft: "3px solid var(--amber)" }}>
        <h4><ImageOff size={14} style={{ verticalAlign: -2, marginRight: 6 }} />We need a different photo</h4>
        <div className="small" style={{ lineHeight: 1.6 }}>
          {PHOTO_TYPE_HELP[rel.predicted] || "This photo could not be used to assess the item's condition."}
        </div>
        <div className="small mt-8" style={{ lineHeight: 1.6 }}>{WHAT_TO_SEND}</div>
        <div className="tiny muted mt-8">Your claim is still being processed — this does not count against you.</div>
      </div>
    );
  }

  return (
    <div className="ai-box">
      <h4><ScanEye size={14} style={{ verticalAlign: -2, marginRight: 6 }} />Evidence relevance</h4>
      <div className="metric-row"><span className="m-k">Usable as condition evidence</span>
        <span className="m-v" style={{ color: ok ? "var(--green)" : "var(--amber)" }}>
          {ok ? "Yes" : "No"}</span></div>
      <div className="metric-row"><span className="m-k">Photograph type</span>
        <span className="m-v" style={{ textTransform: "capitalize" }}>{rel.predicted}</span></div>
      {role === "analyst" && (
        <div className="metric-row"><span className="m-k">Margin over runner-up</span>
          <span className="m-v mono">{rel.confidence}</span></div>
      )}
      <div className="tiny muted mt-8">{rel.reason}</div>
      {!ok && (
        <div className="tiny mt-8" style={{ color: "var(--amber)" }}>
          Damage assessment was not run on this photo. A severity model asked about a
          non-condition image will still return a number — so it was not asked.
        </div>
      )}
    </div>
  );
}

/* ---------- Reference images the machine matched against (analyst only) ---------- */
export function ReferenceMatches({ grounding, role }: { grounding: any; role: Role }) {
  if (role !== "analyst" || !grounding?.available || !grounding.neighbours?.length) return null;
  return (
    <div className="ai-box">
      <h4><FileSearch size={14} style={{ verticalAlign: -2, marginRight: 6 }} />Nearest reference images</h4>
      <div className="tiny muted" style={{ marginBottom: 8 }}>
        Advisory context only — these do not affect the severity score or the decision.
      </div>
      <div style={{ display: "flex", gap: 6, overflowX: "auto", paddingBottom: 4 }}>
        {grounding.neighbours.slice(0, 5).map((n: any) => (
          <figure key={n.id} style={{ margin: 0, flex: "none", width: 82, textAlign: "center" }}>
            <img src={n.thumbnail} alt={n.category}
                 style={{ width: 82, height: 62, objectFit: "cover", borderRadius: 6,
                          border: "1px solid var(--line)" }} />
            <figcaption className="tiny muted mono" style={{ marginTop: 2 }}>{n.similarity}</figcaption>
            <figcaption className="tiny muted" style={{ fontSize: 9.5 }}>
              {String(n.category).replace(/_/g, " ")}</figcaption>
          </figure>
        ))}
      </div>
      <div className="metric-row mt-8"><span className="m-k">Agreement</span>
        <span className="m-v mono">{grounding.agreement}</span></div>
      <div className="tiny muted mt-8">
        {grounding.confident
          ? "Top match is above the confidence floor and the nearest neighbours agree."
          : "Below the confidence floor — shown for context, not relied upon."}
      </div>
    </div>
  );
}

/* ---------- Document extraction and cross-check ---------- */
export function DocumentChecks({ doc, role }: { doc: any; role: Role }) {
  if (!doc?.available) return null;
  const decided = (doc.checks || []).filter((c: any) => c.result !== "not_present");

  if (doc.readable === false) {
    return (
      <div className="ai-box" style={{ borderLeft: "3px solid var(--amber)" }}>
        <h4><AlertTriangle size={14} style={{ verticalAlign: -2, marginRight: 6 }} />Document too unclear to read</h4>
        <div className="small" style={{ lineHeight: 1.6 }}>
          {role === "card_member"
            ? "We could not read this document reliably. Please upload a clearer photo or the original PDF."
            : doc.summary}
        </div>
      </div>
    );
  }

  return (
    <div className="ai-box">
      <h4><FileSearch size={14} style={{ verticalAlign: -2, marginRight: 6 }} />Document checked against the record</h4>
      {decided.length === 0 && (
        <div className="small muted">No field in this document could be compared to the transaction record.</div>
      )}
      {decided.map((c: any, i: number) => (
        <div className="metric-row" key={i}>
          <span className="m-k" style={{ textTransform: "capitalize" }}>{String(c.name).replace(/_/g, " ")}</span>
          <span className="m-v" style={{ color: c.result === "match" ? "var(--green)" : "var(--red)" }}>
            {c.result === "match"
              ? <><CheckCircle2 size={12} style={{ verticalAlign: -2 }} /> agrees</>
              : <><AlertTriangle size={12} style={{ verticalAlign: -2 }} /> disagrees</>}
          </span>
        </div>
      ))}
      {role !== "card_member" && decided.map((c: any, i: number) =>
        c.detail ? <div className="tiny muted" key={`d${i}`} style={{ padding: "1px 0" }}>{c.detail}</div> : null)}
      {role === "analyst" && (
        <>
          <div className="metric-row mt-8"><span className="m-k">Read by</span>
            <span className="m-v mono">{doc.method}</span></div>
          <div className="metric-row"><span className="m-k">Reliability adjustment</span>
            <span className="m-v mono">{doc.adjustment >= 0 ? "+" : ""}{doc.adjustment}</span></div>
        </>
      )}
      <div className="tiny muted mt-8">{doc.summary}</div>
    </div>
  );
}

/* ---------- Retrieved rule citations ---------- */
export function RuleCitations({ citations, role }: { citations: any[]; role: Role }) {
  if (!citations?.length) return null;
  const shown = role === "card_member" ? citations.slice(0, 1) : citations.slice(0, 3);
  return (
    <div className="ai-box">
      <h4><Quote size={14} style={{ verticalAlign: -2, marginRight: 6 }} />Governing rules</h4>
      {shown.map((c: any, i: number) => (
        <div key={i} style={{ marginBottom: 10 }}>
          <div className="small" style={{ lineHeight: 1.55 }}>“{String(c.quote || "").slice(0, 260)}…”</div>
          <div className="tiny muted mt-8" style={{ fontFamily: "ui-monospace, Menlo, monospace" }}>
            {c.citation}
          </div>
          {role === "analyst" && (
            <div className="tiny muted">
              {c.publisher} · in force on {c.as_of || "the transaction date"} · sha256 {String(c.version_sha256 || "").slice(0, 12)}
            </div>
          )}
        </div>
      ))}
      {role === "analyst" && (
        <div className="tiny muted">
          <HelpCircle size={11} style={{ verticalAlign: -1, marginRight: 4 }} />
          Retrieved from the published rulebook as in force on the transaction date — not today's edition.
        </div>
      )}
    </div>
  );
}
