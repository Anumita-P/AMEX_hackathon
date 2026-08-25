import { useCallback, useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import {
  Zap, FileSearch, Scale, ShieldAlert, Image as ImageIcon, FileText, Table2,
  ScrollText, GitCompareArrows, History, Store, User, ClipboardList, BadgeCheck, Lock,
} from "lucide-react";
import { ACTION_META, api, fmtINR, pct, responseDeadline, statusLabel } from "../api";
import { ActionBadge, AuditTrail, BandBadge, ContributionRows, FactRow, IntegrityBadge, SectionLabel } from "../components/shared";
import { PipelineOverlay, usePipeline } from "../components/pipeline";
import { EvidenceViewer } from "../components/viewer";
import { LiveResolution, EvidenceRequest, EvidenceWindows } from "../components/live";


/** Turn an API failure into a sentence a person can act on.
 *
 * The transport error carried the raw body through to the screen, so a closed
 * response window - an ordinary, expected state - appeared as
 * `409: {"detail":{"error":"response_window_closed",...}}`. A deadline passing
 * is not a malfunction and must not be presented as one.
 */
function friendlyError(e: any, fallback: string): string {
  const raw = String(e?.message ?? "");
  const m = raw.match(/\{[\s\S]*\}/);
  if (m) {
    try {
      const body = JSON.parse(m[0]);
      const detail = body.detail ?? body;
      if (typeof detail === "object" && detail?.message) return detail.message;
      if (typeof detail === "string") return detail;
    } catch { /* fall through to the generic message */ }
  }
  if (/^40[13]/.test(raw)) return "You are not allowed to do that on this case.";
  if (/^404/.test(raw)) return "That case could not be found.";
  return fallback;
}


export default function CaseWorkspace({ portal, caseId: propId }: { portal: "analyst" | "merchant" | "cardmember"; caseId?: string }) {
  const params = useParams();
  const id = propId || params.id;
  const [bundle, setBundle] = useState<any>(null);
  const [err, setErr] = useState("");
  const [viewEv, setViewEv] = useState<any>(null);
  const [cf, setCf] = useState<any>(null);
  const [override, setOverride] = useState({ action: "accept", new_action: "AUTO_APPROVE", reason: "" });
  const [overrideMsg, setOverrideMsg] = useState("");
  const [vocab, setVocab] = useState<string[]>([]);
  const [askCM, setAskCM] = useState<string[]>([]);
  const [askM, setAskM] = useState<string[]>([]);
  const [reqNote, setReqNote] = useState("");
  const [reqMsg, setReqMsg] = useState("");
  const [respText, setRespText] = useState("");
  const [respMsg, setRespMsg] = useState("");
  const pipe = usePipeline();

  // Identity comes from the authenticated session (bearer token) attached by the
  // API client; the backend scopes every read to that actor server-side.
  const load = useCallback(() => {
    api.get(`/api/cases/${id}`).then(setBundle).catch(e => setErr(String(e)));
  }, [id]);
  useEffect(() => { load(); }, [load]);

  if (err) return <div className="page"><div className="notice warn">{err} <Link to="/analyst">Back</Link></div></div>;
  if (!bundle) return <div className="page muted">Loading case…</div>;

  const d = bundle.dispute;
  const decided = !!d.decision_action;
  const explanationFacts = d.explanation_facts ? JSON.parse(d.explanation_facts) : null;
  const burden = d.burden ? JSON.parse(d.burden) : null;
  const integrityReasons = d.integrity_reasons ? JSON.parse(d.integrity_reasons) : [];
  const isAnalyst = portal === "analyst";
  const isMerchant = portal === "merchant";
  const isMember = portal === "cardmember";

  const runPipeline = () => pipe.run(d.id);

  const submitResponse = async () => {
    setRespMsg("");
    try {
      // Evidence is uploaded against its requirement in EvidenceRequest; the
      // response itself is the merchant's statement.
      const out = await api.post(`/api/cases/${d.id}/merchant-response`, { statement: respText, evidence: [] });
      // `recalculation` is null whenever the case is NOT yet ready to weigh -
      // most often because the other party still owes evidence. That is the
      // normal path for a merchant who answers first, and the page used to
      // dereference it blindly: "can't access property action, q.recalculation
      // is null". The response HAD been saved, so refreshing appeared to fix
      // it, which is the worst version of a bug - it looks intermittent.
      if (out.recalculation) {
        const r = out.recalculation;
        setRespMsg(`Response recorded. The case was re-assessed: ${
          ACTION_META[r.action]?.label || r.action} (score ${
          r.score > 0 ? "+" : ""}${Number(r.score).toFixed(2)}).`);
      } else {
        setRespMsg(`Response recorded.${out.waiting_for
          ? ` The decision is not final yet — ${out.waiting_for}.`
          : " It will be weighed when the case is ready."}`);
      }
      setRespText("");
      load();
    } catch (e: any) { setRespMsg(friendlyError(e, "Your response could not be saved.")); }
  };

  const submitOverride = async () => {
    setOverrideMsg("");
    try {
      const out = await api.post(`/api/cases/${d.id}/analyst-action`, {
        analyst: "analyst.demo", action: override.action,
        new_action: ["modify", "override"].includes(override.action) ? override.new_action : null,
        reason: override.reason || null,
      });
      setOverrideMsg(`Recorded: ${out.original_action} → ${out.final_action} (feedback loop updated)`);
      load();
    } catch (e: any) { setOverrideMsg(friendlyError(e, "The override could not be recorded.")); }
  };

  /* An evidence request has to name WHO and WHAT, or the party on the other
     end cannot act on it. The API refuses free text for the same reason: an
     item the vocabulary does not know is one the portals cannot list, the gate
     cannot check and the scorer cannot consume. */
  const loadVocabulary = async () => {
    if (vocab.length) return;
    try { setVocab((await api.get("/api/evidence-vocabulary")).items || []); }
    catch { /* the select falls back to a free list; the API still validates */ }
  };

  const submitEvidenceRequest = async () => {
    setReqMsg("");
    if (!askCM.length && !askM.length) {
      setReqMsg("Name at least one item for at least one party."); return;
    }
    try {
      const out = await api.post(`/api/cases/${d.id}/request-evidence`, {
        analyst: "analyst.demo", card_member: askCM, merchant: askM,
        note: reqNote || null,
      });
      const said = Object.entries(out.parties).map(([who, p]: any) =>
        `${who.replace("_", " ")}: ${p.items.join(", ")} — ${Math.round(p.seconds_left / 60)} min`);
      setReqMsg(`Requested. ${said.join(" · ")}. Both portals now list it and the window is running.`);
      setAskCM([]); setAskM([]); setReqNote("");
      load();
    } catch (e: any) { setReqMsg(friendlyError(e, "The request could not be sent.")); }
  };

  const runCounterfactual = async () => {
    setCf(null);
    try { setCf(await api.post(`/api/cases/${d.id}/counterfactual`)); }
    catch (e: any) { setCf({ error: String(e) }); }
  };

  /* ================= CARD MEMBER — simple, trust-first ================= */
  if (isMember) {
    /* Split by direction. `signal` is the engine's own -1..+1 lean; the note
       text alone never says which way a factor pointed, which is how a factor
       that counted AGAINST the claim ended up listed among the reasons it
       succeeded. Anything contributing less than 0.005 is rounding noise. */
    const scored = (explanationFacts || []).filter(
      (f: any) => typeof f.signal === "number" && Math.abs(f.contribution ?? 0) >= 0.005);
    const supported = scored.filter((f: any) => f.signal > 0);
    const against = scored.filter((f: any) => f.signal < 0);
    const sentence = (t: string) => (t ? t.charAt(0).toUpperCase() + t.slice(1) : t);
    return (
      <div className="page" style={{ maxWidth: 880 }}>
        <Link to="/cardmember" className="small muted">← My disputes</Link>
        <div className="panel mt" style={{ borderTop: "2px solid var(--blue)" }}>
          <div className="panel-body">
            <div className="row spread">
              <div>
                <div className="tiny muted">Dispute {d.case_no}</div>
                <h2 style={{ fontSize: 16 }}>{bundle.product?.name || "Transaction"} · {fmtINR(d.amount_at_risk)}</h2>
                <div className="small muted mt-8">against {bundle.merchant?.name}</div>
              </div>
              <ActionBadge action={d.decision_action} />
            </div>
            <div className="divider" />
            <div className="tl">
              <div className="tl-item done"><div className="tl-t">Filed</div><div className="tl-d">{(d.filed_at || "").slice(0, 10)} — we received your dispute</div></div>
              <div className={`tl-item ${decided ? "done" : "muted"}`}><div className="tl-t">Evidence gathered</div><div className="tl-d">Transaction, delivery and merchant records collected automatically</div></div>
              <div className={`tl-item ${decided ? "done" : "muted"}`}><div className="tl-t">Reviewed</div><div className="tl-d">Every item scored against what the rules require</div></div>
              <div className={`tl-item ${decided ? "done" : "muted"}`}><div className="tl-t">Decided</div><div className="tl-d">{decided ? "Outcome and the reasons behind it, below" : "In progress"}</div></div>
            </div>
          </div>
        </div>

        {/* Resolution started when this dispute was filed. While it runs, the
            customer watches it rather than waiting for a status email. */}
        {!decided && <div className="mt"><LiveResolution disputeId={d.id} tone="customer" onDone={load} /></div>}
        {!decided && <EvidenceWindows disputeId={d.id} viewer="card_member" onReady={load} />}

        {/* What we still need from THEM, phrased as what each item answers.
            Scoped server-side, so this shows the card member's items only. */}
        <EvidenceRequest caseId={d.id} onUploaded={load} />

        {decided && (
          <div className="two-col mt">
            {/* The customer's own outcome was the plainest thing on the page,
                while the analyst got the designed one. This is the moment the
                whole product exists for - somebody finding out what happened to
                their money - so it carries the same weight as the analyst view,
                in their language rather than the engine's. */}
            {(() => {
              const tone = d.decision_action === "AUTO_APPROVE" ? "approve"
                : (d.decision_action === "AUTO_DENY" || d.decision_action === "REPRESENT") ? "deny"
                : d.decision_action === "REQUEST_MORE_EVIDENCE" ? "request" : "escalate";
              const title =
                d.decision_action === "AUTO_APPROVE" ? "Resolved in your favour" :
                d.decision_action === "AUTO_DENY" ? "Resolved in favour of the merchant" :
                d.decision_action === "REPRESENT" ? "Resolved in favour of the merchant" :
                d.decision_action === "REQUEST_MORE_EVIDENCE" ? "We need a little more evidence" :
                "Under human review";
              const next =
                d.decision_action === "AUTO_APPROVE" ? "Your refund is on its way - it reaches your card in 3–5 business days." :
                d.decision_action === "REQUEST_MORE_EVIDENCE" ? "We may come back to you for a little more information." :
                (d.decision_action === "AUTO_DENY" || d.decision_action === "REPRESENT")
                  ? "The evidence supported the merchant's account on this occasion." :
                "A specialist is reviewing your case and will be in touch.";
              return (
                <div className={`verdict ${tone}`} style={{ marginTop: 0 }}>
                  <div className="verdict-head">
                    <ActionBadge action={d.decision_action} />
                    <div className="verdict-title">{title}</div>
                  </div>
                  <div className="verdict-sub">{next}</div>
                  {d.refund_amount != null && (
                    <div className="verdict-figures">
                      <div className="vfig">
                        <div className="k">Refund to your card</div>
                        <div className="v">{fmtINR(d.refund_amount)}</div>
                      </div>
                    </div>
                  )}
                </div>
              );
            })()}
            <div className="panel"><div className="panel-body">
              <SectionLabel icon={<FileSearch size={12} />}>Why this decision</SectionLabel>
              {/* Two corrections here, both about not misleading the card member.

                  Direction was missing. Every factor was listed identically, so a
                  factor that counted AGAINST the claim read as a reason it
                  succeeded — on this very case, merchant documentation scored
                  -0.45 and appeared alongside the reasons Rahul won.

                  Weights were shown as percentages. "Product Condition (30%)" is
                  the scoring machinery, not an explanation. It tells a customer
                  nothing they can act on, and invites "why 30?" with no answer
                  that helps them. The analyst view keeps the weights, because
                  auditing the arithmetic is that role's job. */}
              {supported.length > 0 && (
                <>
                  <div className="tiny muted" style={{ marginBottom: 6 }}>What supported your claim</div>
                  {supported.map((f: any, i: number) => (
                    <div className="fact-chip" key={`s${i}`}>
                      <span style={{ color: "var(--green)", fontWeight: 700, marginRight: 8 }}>✓</span>
                      <span>{sentence(f.note)}</span>
                    </div>
                  ))}
                </>
              )}
              {against.length > 0 && (
                <>
                  <div className="tiny muted" style={{ margin: "12px 0 6px" }}>What counted against it</div>
                  {against.map((f: any, i: number) => (
                    <div className="fact-chip" key={`a${i}`}>
                      <span style={{ color: "var(--amber)", fontWeight: 700, marginRight: 8 }}>–</span>
                      <span>{sentence(f.note)}</span>
                    </div>
                  ))}
                </>
              )}
              {!supported.length && !against.length && <div className="small muted">Your case is being prepared.</div>}
            </div></div>
          </div>
        )}
        <div className="panel mt"><div className="panel-body">
          <SectionLabel icon={<ClipboardList size={12} />}>Evidence we looked at ({bundle.evidence.length})</SectionLabel>
          {/* A single dot-separated run of nine titles is unreadable, and it hid
              the fact worth seeing: that both sides contributed. Grouped by who
              supplied each item, which is the distinction a customer cares about. */}
          <div className="evidence-groups">
            {[["You provided", (e: any) => e.source === "card_member"],
              ["The merchant provided", (e: any) => e.source === "merchant"],
              ["Collected automatically", (e: any) => e.source !== "card_member" && e.source !== "merchant"]]
              .map(([label, pred]: any) => {
                const items = bundle.evidence.filter(pred);
                if (!items.length) return null;
                return (
                  <div className="evidence-group" key={label}>
                    <div className="tiny muted evidence-group-label">{label}</div>
                    <ul className="evidence-list">
                      {items.map((e: any) => <li key={e.id}>{e.title}</li>)}
                    </ul>
                  </div>
                );
              })}
          </div>
          <div className="tiny muted mt-8">You and the merchant see the same reasoning.</div>
        </div></div>
      </div>
    );
  }

  /* ================= ANALYST + MERCHANT workspace ================= */
  const dl = responseDeadline(d);
  return (
    <div className="page">
      {/* ---------- case header ---------- */}
      <div className="case-head">
        <div className="row spread" style={{ alignItems: "flex-start" }}>
          <div style={{ minWidth: 0 }}>
            <div className="ch-top">
              <span className="ch-id mono">{d.case_no}</span>
              <ActionBadge action={d.decision_action} />
              <IntegrityBadge score={d.integrity_score} flag={d.integrity_flag} />
              <span className="tag">{statusLabel(d.status)}</span>
            </div>
            <div className="ch-parties">
              <b>{bundle.card_member?.name}</b> → <b>{bundle.merchant?.name}</b>
              {"  ·  "}{bundle.product?.name} · <b className="num">{fmtINR(d.amount_at_risk)}</b>
            </div>
          </div>
          {isAnalyst && (
            <button className="btn btn-run" onClick={runPipeline}
                    title={decided
                      ? "Re-run the pipeline and watch each stage"
                      : "Weigh the case now, without waiting for the response windows to close"}>
              <Zap size={14} /> {decided ? "Replay the reasoning" : "Assess now (override)"}
            </button>
          )}
        </div>
        <div className="ch-meta">
          <div className="m-item"><div className="m-k">Filed</div><div className="m-v">{(d.filed_at || "").slice(0, 10)}</div></div>
          <div className="m-item"><div className="m-k">Transaction</div><div className="m-v mono">{bundle.transaction?.auth_code}</div></div>
          <div className="m-item"><div className="m-k">Channel</div><div className="m-v" style={{ textTransform: "capitalize" }}>{bundle.transaction?.channel}</div></div>
          {isAnalyst && <div className="m-item"><div className="m-k">Dispute type</div><div className="m-v mono">{d.internal_type || "pending"}</div></div>}
          <div className="m-item"><div className="m-k">Network reason code</div><div className="m-v mono">{d.reason_code ? `Amex ${d.reason_code}` : "—"}</div></div>
          <div className="m-item"><div className="m-k">Merchant dispute rate</div><div className="m-v">{bundle.merchant?.dispute_rate}%</div></div>
        </div>
      </div>

      {/* Automatic resolution, for the two internal roles. An analyst should see
          that the case arrived already reasoned; a merchant should see that a
          decision is forming while their response window is open. */}
      {!decided && <div className="mt"><LiveResolution disputeId={d.id} onDone={load} /></div>}
      {!decided && <EvidenceWindows disputeId={d.id}
                                    viewer={isMerchant ? "merchant" : "analyst"}
                                    onReady={load} />}

      {/* What the MERCHANT owes, with the question each item answers. Scoped
          server-side; an analyst gets both sides here. */}
      {(isMerchant || isAnalyst) && <EvidenceRequest caseId={d.id} onUploaded={load} />}

      {/* ---------- three-column workspace ---------- */}
      <div className="ws">
        {/* LEFT — case overview */}
        <div className="ws-col">
          <SectionLabel>Case overview</SectionLabel>
          <FactRow k="Cardholder" v={bundle.card_member?.name} />
          <FactRow k="Card" v={<span className="mono">•••• {bundle.card_member?.card_last4 || "0000"}</span>} />
          <FactRow k="Merchant" v={bundle.merchant?.name} />
          <FactRow k="Dispute" v={<span className="mono">{d.case_no}</span>} />
          <FactRow k="Transaction" v={<span className="mono">TXN-{(d.transaction_id || "").replace(/^T-/, "") || "—"}</span>} />
          <FactRow k="Amount at risk" v={<span className="num">{fmtINR(d.amount_at_risk)}</span>} />
          <FactRow k="Evidence items" v={bundle.evidence.length} />
          <FactRow k="Responses" v={bundle.merchant_responses?.length || 0} />
          <div className="small muted mt-8" style={{ lineHeight: 1.55 }}>“{d.description}”</div>

          {isAnalyst && (
            <>
              <SectionLabel style={{ marginTop: 14 }}>Classification</SectionLabel>
              {d.internal_type ? (
                <>
                  <FactRow k="Category" v={<span className="badge tone-navy mono">{d.internal_type}</span>} />
                  <FactRow k="Network" v="American Express" />
                  <FactRow k="Reason code" v={<span className="mono">Amex {d.reason_code}</span>} />
                </>
              ) : <div className="small muted">Not classified yet — run the pipeline.</div>}
            </>
          )}

          <SectionLabel style={{ marginTop: 14 }}>Burden of proof</SectionLabel>
          {burden ? (
            <>
              <FactRow k="Borne by" v={burden.bearer} />
              <div className="small mt-8" style={{ lineHeight: 1.5 }}>{burden.obligation}</div>
              <div className="tiny muted mt-8">This burden is met by any of: {burden.satisfies_with?.join("; ")}</div>
              <div className="tiny mt-8" style={{ color: "var(--amber-ink)" }}>If not met: {burden.default_if_not_met}</div>
              {isAnalyst && <div className="tiny muted mt-8 mono">Rule [{burden.rule}]</div>}
            </>
          ) : <div className="small muted">Available after the pipeline runs.</div>}
        </div>

        {/* CENTER — evidence investigation */}
        <div className="ws-col">
          <div className="row spread mb">
            <SectionLabel style={{ margin: 0 }} icon={<FileSearch size={12} />}>
              Evidence investigation · {bundle.evidence.length} items
            </SectionLabel>
            <span className="tiny muted">click any item to inspect</span>
          </div>
          <div className="ev-grid">
            {bundle.evidence.map((ev: any) => (
              <div className="ev-tile" key={ev.id} onClick={() => setViewEv(ev)}>
                <div className="ev-thumb">
                  {ev.asset_path
                    ? <img src={ev.asset_path} alt={ev.title} loading="lazy" />
                    : ev.kind === "image" ? <ImageIcon size={20} /> : ev.kind === "document" ? <FileText size={20} /> : <Table2 size={20} />}
                </div>
                <div className="ev-info">
                  <div className="ev-title">{ev.title}</div>
                  <div className="ev-meta">
                    <span className="ev-src">
                      {ev.kind !== "structured" && <Lock size={10} style={{ verticalAlign: -1, marginRight: 3 }} />}
                      {ev.source.replace(/_/g, " ")}{ev.kind !== "structured" ? " · Protected" : ""}
                    </span>
                    {ev.band
                      ? <span className={`badge tone-${ev.band === "STRONG" ? "green" : ev.band === "MODERATE" ? "amber" : "red"}`} style={{ fontSize: 9.5 }}>
                          {ev.band} · <span className="num">{ev.strength}</span>
                        </span>
                      : <span className="tiny muted">unscored</span>}
                  </div>
                </div>
              </div>
            ))}
          </div>

          {isMerchant && (
            <div className="mt">
              <div className="row spread mb">
                <SectionLabel style={{ margin: 0 }} icon={<Store size={12} />}>Your response window</SectionLabel>
                {dl && !["RESOLVED", "DECIDED"].includes(d.status)
                  ? <span className={`badge ${dl.daysLeft <= 3 ? "tone-red" : "tone-amber"}`}>deadline {dl.date} · {dl.daysLeft} days remaining</span>
                  : <span className="tag">window closed</span>}
              </div>
              <div className="notice info mb">
                <div>The evidence above is being reviewed. Add your side — a statement plus supporting
                documents — and the decision will be recalculated.
                <b> No response before the deadline defaults the outcome toward the card member.</b></div>
              </div>
              <div className="field">
                <label>Response statement</label>
                <textarea rows={3} value={respText} onChange={e => setRespText(e.target.value)}
                          placeholder='e.g. "Pre-shipment QC confirms the screen was intact when packed."' />
              </div>
              {/* Documents go through "Evidence window" above, which lists the
                  items THIS dispute type actually requires and uploads against
                  them. What used to be here were two controls that could not
                  help: a checkbox list of six fixed items that attached a canned
                  demo document rather than anything the merchant owned, and a
                  file picker hard-wired to the item name "uploaded_receipt",
                  which no requirement asks for - so a real file went in and
                  satisfied nothing. Both are gone; there is one evidence surface
                  now, and it is the same one the card member gets. */}
              <div className="notice info mt">
                <div>Documents attach to the specific items listed under
                <b> Evidence window</b> above, so each one answers the question it
                was asked for. This box is for your written account.</div>
              </div>
              <button className="btn btn-primary mt" disabled={!respText.trim()} onClick={submitResponse}>Submit response</button>
              {respMsg && <div className="notice good mt"><div>{respMsg}</div></div>}
              {bundle.merchant_responses?.length > 0 && (
                <div className="mt">
                  <SectionLabel>Submitted responses</SectionLabel>
                  {bundle.merchant_responses.map((r: any) => (
                    <div className="fact-chip" key={r.id}><span className="f-dim">{(r.submitted_at || "").slice(0, 10)}</span>{r.statement}</div>
                  ))}
                </div>
              )}
            </div>
          )}

          {isAnalyst && (
            <>
              <SectionLabel style={{ marginTop: 16 }} icon={<History size={12} />}>Audit trail</SectionLabel>
              <div className="wrap-scroll" style={{ maxHeight: 280 }}>
                <AuditTrail events={bundle.audit_trail} limit={40} />
              </div>
            </>
          )}
        </div>

        {/* RIGHT — decision intelligence */}
        <div className="ws-col ws-right">
          <SectionLabel icon={<Scale size={12} />}>Decision</SectionLabel>
          {!decided && (
            <div className="small muted">
              {isAnalyst ? "Run the pipeline to compute the decision." : "The decision is being prepared."}
            </div>
          )}
          {decided && (
            <>
              <div className="decision-score">
                {isAnalyst && (
                  <span className="ds-val" style={{ color: d.decision_score > 0 ? "var(--green)" : d.decision_score < 0 ? "var(--red)" : "var(--amber)" }}>
                    {d.decision_score >= 0 ? "+" : ""}{d.decision_score?.toFixed(2)}
                  </span>
                )}
                <ActionBadge action={d.decision_action} />
              </div>
              {isAnalyst ? (
                <>
                  <div className="decision-stats">
                    <div className="dstat"><div className="d-k">Confidence</div><div className="d-v">{pct(d.decision_confidence)}</div></div>
                    <div className="dstat"><div className="d-k">Refund</div><div className="d-v">{d.refund_amount != null ? fmtINR(d.refund_amount) : "—"}</div></div>
                    <div className="dstat"><div className="d-k">Integrity</div>
                      <div className="d-v" style={{ fontSize: 12 }}>{d.integrity_flag ? <span style={{ color: "var(--amber)" }}>FLAG {Number(d.integrity_score).toFixed(2)}</span> : <span style={{ color: "var(--green)" }}>clear {Number(d.integrity_score ?? 0).toFixed(2)}</span>}</div></div>
                    <div className="dstat"><div className="d-k">Scale</div><div className="d-v" style={{ fontSize: 12 }}>−1 merchant · +1 member</div></div>
                  </div>
                  <SectionLabel style={{ marginTop: 12 }}>Weighted contributions</SectionLabel>
                  <ContributionRows contributions={Object.fromEntries((explanationFacts || []).filter((f: any) => f.weight != null).map((f: any) => [f.dimension, f]))} />
                </>
              ) : (
                d.refund_amount != null && (
                  <div className="notice good mt"><div><b>Refund: {fmtINR(d.refund_amount)}</b></div></div>
                )
              )}
            </>
          )}

          {isAnalyst && d.integrity_flag ? (
            <div className="notice flag mt">
              <div><ShieldAlert size={13} style={{ verticalAlign: -2 }} /> <b>Advisory only — never auto-denies.</b>
                <ul style={{ margin: "5px 0 0", paddingLeft: 15 }}>{integrityReasons.map((r: string, i: number) => <li key={i}>{r}</li>)}</ul>
              </div>
            </div>
          ) : null}

          {/* The most important thing on the page used to be one long
              paragraph containing the outcome, every dimension, the burden of
              proof and the citation. Split into a headline, one card per
              factor, and the rule quoted separately - the same content, read
              in the order a person actually asks for it. */}
          {decided && (() => {
            const tone = d.decision_action === "AUTO_APPROVE" ? "approve"
              : d.decision_action === "AUTO_DENY" ? "deny"
              : d.decision_action === "REQUEST_MORE_EVIDENCE" ? "request" : "escalate";
            const factors = (explanationFacts || []).filter((f: any) => f.weight != null);
            // The explanation is assembled sentence-per-clause upstream; the
            // burden and the citation are the last two, and they belong in
            // their own block rather than trailing a wall of prose.
            const sentences = String(d.explanation || "")
              .split(/(?<=\.)\s+(?=[A-Z])/);
            const ruleBits = sentences.filter((x: string) =>
              /^Governing rule|^Burden of proof/.test(x));
            const headline = sentences.filter((x: string) => !ruleBits.includes(x))[0] || "";
            return (
              <>
                <div className={`verdict ${tone}`}>
                  <div className="verdict-head">
                    <ActionBadge action={d.decision_action} />
                    <div className="verdict-title">{ACTION_META[d.decision_action]?.label || d.decision_action}</div>
                  </div>
                  <div className="verdict-sub">{headline}</div>
                  <div className="verdict-figures">
                    <div className="vfig"><div className="k">Score</div>
                      <div className="v">{d.decision_score > 0 ? "+" : ""}{Number(d.decision_score).toFixed(2)}</div></div>
                    <div className="vfig"><div className="k">Confidence</div>
                      <div className="v">{pct(d.decision_confidence)}</div></div>
                    {d.refund_amount != null && (
                      <div className="vfig"><div className="k">Refund</div>
                        <div className="v">{fmtINR(d.refund_amount)}</div></div>)}
                  </div>
                </div>

                {factors.length > 0 && (
                  <>
                    <SectionLabel icon={<ScrollText size={12} />}>What decided it</SectionLabel>
                    <div className="factors">
                      {factors
                        .slice()
                        .sort((a: any, b: any) => Math.abs(b.contribution) - Math.abs(a.contribution))
                        .map((f: any) => {
                          const pctW = Math.min(50, Math.abs(f.signal ?? 0) * 50);
                          return (
                            <div className="factor" key={f.dimension}>
                              <div className="factor-head">
                                <span className="factor-name">
                                  {String(f.dimension).replace(/_/g, " ")}</span>
                                <span className="factor-w">{Math.round((f.weight || 0) * 100)}%</span>
                              </div>
                              <div className="factor-bar">
                                <i className={(f.signal ?? 0) >= 0 ? "pos" : "neg"}
                                   style={{ width: `${pctW}%` }} />
                              </div>
                              <div className="factor-note">{f.note}</div>
                            </div>
                          );
                        })}
                    </div>
                  </>
                )}

                {ruleBits.length > 0 && (
                  <div className="rule-quote">
                    {ruleBits.map((r: string, i: number) => <div key={i}>{r}</div>)}
                    <span className="src">Retrieved from the rulebook in force on the
                      transaction date.</span>
                  </div>
                )}
              </>
            );
          })()}

          {isAnalyst && decided && (
            <>
              <SectionLabel style={{ marginTop: 14 }} icon={<GitCompareArrows size={12} />}>Counterfactual fairness check</SectionLabel>
              <button className="btn btn-ghost btn-sm" onClick={runCounterfactual}>Run attribute-swap simulation</button>
              {cf?.error && <div className="notice warn mt"><div>{cf.error}</div></div>}
              {cf && !cf.error && (
                <div className="mt-8">
                  <FactRow k="Original outcome" v={<ActionBadge action={cf.original.action} size="sm" />} />
                  <FactRow k="Counterfactual" v={<ActionBadge action={cf.counterfactual.action} size="sm" />} />
                  <FactRow k="Swapped attributes" v={<span className="tiny">{cf.swapped_attributes.join(", ")}</span>} />
                  <div className={`notice ${cf.invariant ? "good" : "warn"} mt`}>
                    <div>{cf.invariant ? "✓ Decision invariant" : "⚠ Outcome changed"} — {cf.verdict}</div>
                  </div>
                </div>
              )}

              <SectionLabel style={{ marginTop: 14 }} icon={<User size={12} />}>Analyst decision</SectionLabel>
              <div className="field">
                <label>Action</label>
                <select value={override.action} onChange={e => setOverride(o => ({ ...o, action: e.target.value }))}>
                  <option value="accept">Accept AI recommendation</option>
                  <option value="modify">Modify outcome</option>
                  <option value="override">Override outcome</option>
                  <option value="request_more_evidence">Require more evidence</option>
                  <option value="escalate">Escalate</option>
                </select>
              </div>
              {["modify", "override"].includes(override.action) && (
                <div className="field mt">
                  <label>New outcome</label>
                  <select value={override.new_action} onChange={e => setOverride(o => ({ ...o, new_action: e.target.value }))}>
                    {["AUTO_APPROVE", "AUTO_DENY", "REPRESENT", "REQUEST_MORE_EVIDENCE", "ESCALATE_TO_ANALYST"].map(a =>
                      <option key={a} value={a}>{a}</option>)}
                  </select>
                </div>
              )}
              <div className="field mt">
                <label>Reason {["modify", "override"].includes(override.action) && <span style={{ color: "var(--red)" }}>*</span>}</label>
                <textarea rows={2} value={override.reason} onChange={e => setOverride(o => ({ ...o, reason: e.target.value }))}
                          placeholder="Required for modify/override — stored in the audit trail & feedback loop" />
              </div>
              <button className="btn btn-primary mt" onClick={submitOverride}>Record decision</button>
              {overrideMsg && <div className="notice good mt"><div>{overrideMsg}</div></div>}

              <SectionLabel style={{ marginTop: 16 }} icon={<User size={12} />}>Request evidence</SectionLabel>
              <div className="muted" style={{ fontSize: 11, marginBottom: 6 }}>
                Naming the party and the item is what makes the request answerable: each
                party asked is notified, the item appears as outstanding in their portal
                with an upload box, and a fresh window starts for them.
              </div>
              <div className="field">
                <label>From the card member</label>
                <select multiple size={4} value={askCM} onFocus={loadVocabulary}
                        onChange={e => setAskCM(Array.from(e.target.selectedOptions, o => o.value))}>
                  {vocab.map(v => <option key={`cm-${v}`} value={v}>{v.replace(/_/g, " ")}</option>)}
                </select>
              </div>
              <div className="field mt">
                <label>From the merchant</label>
                <select multiple size={4} value={askM} onFocus={loadVocabulary}
                        onChange={e => setAskM(Array.from(e.target.selectedOptions, o => o.value))}>
                  {vocab.map(v => <option key={`m-${v}`} value={v}>{v.replace(/_/g, " ")}</option>)}
                </select>
              </div>
              <div className="field mt">
                <label>Note to the party (optional)</label>
                <textarea rows={2} value={reqNote} onChange={e => setReqNote(e.target.value)}
                          placeholder="e.g. The first upload was too blurred to read." />
              </div>
              <button className="btn btn-primary mt" onClick={submitEvidenceRequest}>
                Send evidence request
              </button>
              {reqMsg && <div className="notice good mt"><div>{reqMsg}</div></div>}
              {bundle.analyst_overrides?.length > 0 && (
                <div className="mt">
                  {bundle.analyst_overrides.map((o: any) => (
                    <div className="fact-chip" key={o.id}>
                      <span className="f-dim">{o.action_taken}</span>
                      <span className="muted">{o.original_action} → {o.new_action} · {o.reason}</span>
                    </div>
                  ))}
                </div>
              )}
            </>
          )}
        </div>
      </div>

      <PipelineOverlay pipe={pipe} onClosed={load} />
      {viewEv && <EvidenceViewer ev={viewEv} onClose={() => setViewEv(null)} />}
    </div>
  );
}
