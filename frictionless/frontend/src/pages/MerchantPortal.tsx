import { useEffect, useMemo, useState } from "react";
import { useNavigate } from "react-router-dom";
import { Coins, FileWarning, Store, Timer, Download } from "lucide-react";
import { api, fmtINR, responseDeadline, statusLabel } from "../api";
import { getSession } from "../auth";
import { ActionBadge } from "../components/shared";

export default function MerchantPortal() {
  const [cases, setCases] = useState<any[]>([]);
  const nav = useNavigate();
  const session = getSession();
  const business = session?.user.display_name || "your business";

  // The bearer token scopes this to the authenticated merchant server-side.
  useEffect(() => {
    api.get("/api/cases").then(r => setCases(r.cases)).catch(() => setCases([]));
  }, []);

  const open = useMemo(() => cases.filter(c => c.status !== "RESOLVED"), [cases]);
  const atRisk = open.reduce((a, c) => a + (c.amount_at_risk || c.amount_inr || 0), 0);
  // Anything still open is still the merchant's to answer, whatever label it
  // currently carries. The old allow-list left ESCALATED out, so a merchant
  // with two cases awaiting evidence and three escalated was shown "2" - and
  // the three the analyst most wanted a response on were the invisible ones.
  const RESOLVED_STATES = ["RESOLVED", "CLOSED", "DECIDED"];
  const needResponse = open.filter(c => !RESOLVED_STATES.includes(c.status));
  // Two different questions, so two different numbers. Both tiles previously
  // showed `needResponse.length` under different labels.
  const awaitingEvidence = open.filter(c =>
    ["MERCHANT_WINDOW", "REQUESTED_EVIDENCE", "FILED", "AWAITING_EVIDENCE"]
      .includes(c.status));

  return (
    <div className="page">
      <div className="page-head">
        <div>
          <h1>Merchant</h1>
          <div className="sub">Disputes for <b>{business}</b> — the evidence under review and your response window.</div>
        </div>
        <a className="btn btn-ghost btn-sm" href={api.reportUrl("/api/reports/disputes.csv")}>
          <Download size={13} /> Export report (CSV)
        </a>
      </div>

      <div className="metrics">
        <div className="metric dark"><div className="m-label"><Store size={11} /> Open disputes</div>
          <div className="m-value">{open.length}</div><div className="m-sub">for {business}</div></div>
        <div className="metric"><div className="m-label"><Coins size={11} /> Amount at risk</div>
          <div className="m-value">{fmtINR(atRisk)}</div><div className="m-sub">until resolved</div></div>
        <div className="metric"><div className="m-label"><Timer size={11} /> Response windows</div>
          <div className="m-value">{needResponse.length}</div><div className="m-sub">open, awaiting your side</div></div>
        <div className="metric"><div className="m-label"><FileWarning size={11} /> Evidence requested</div>
          <div className="m-value">{awaitingEvidence.length}</div><div className="m-sub">specific items outstanding</div></div>
      </div>

      <div className="panel">
        <div className="panel-head"><h3>Your disputes</h3>
          <span className="hint">{cases.length} case{cases.length === 1 ? "" : "s"}</span></div>
        <table className="table">
          <thead><tr><th>Dispute</th><th>Cardholder</th><th>Card</th><th>Amount</th><th>Filed</th><th>Response deadline</th><th>Status</th><th>Recommendation</th></tr></thead>
          <tbody>
            {cases.map(c => {
              const dl = responseDeadline(c);
              const openCase = !["RESOLVED", "DECIDED"].includes(c.status);
              return (
                <tr key={c.id} onClick={() => nav(`/merchant/case/${c.id}`)}>
                  <td><div style={{ fontWeight: 650 }}>{c.case_no}</div>
                    <div className="cell-id mono">TXN-{(c.transaction_id || "").replace(/^T-/, "") || "—"}</div></td>
                  <td>{c.customer_name}</td>
                  <td className="mono">•••• {c.card_last4 || "0000"}</td>
                  <td className="num">{fmtINR(c.amount_at_risk || c.amount_inr)}</td>
                  <td className="num">{(c.filed_at || "").slice(0, 10)}</td>
                  <td>
                    {openCase && dl
                      ? <span className={`badge ${dl.daysLeft <= 3 ? "tone-red" : dl.daysLeft <= 7 ? "tone-amber" : "tone-gray"}`}>
                          {dl.date} · {dl.daysLeft}d left
                        </span>
                      : <span className="muted small">closed</span>}
                  </td>
                  <td><span className="tag">{statusLabel(c.status)}</span></td>
                  <td><ActionBadge action={c.decision_action} size="sm" /></td>
                </tr>
              );
            })}
            {cases.length === 0 && (
              <tr><td colSpan={8} className="muted" style={{ padding: 16 }}>No disputes for your account.</td></tr>
            )}
          </tbody>
        </table>
      </div>
      <div className="notice info mt" style={{ maxWidth: 860 }}>
        <div><b>Response window is decisive.</b> Open a case to see which evidence is missing and submit
        your side before the deadline.</div>
      </div>
    </div>
  );
}
