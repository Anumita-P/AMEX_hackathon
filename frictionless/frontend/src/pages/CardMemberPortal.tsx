import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { BadgeCheck, Clock, Coins, ShieldCheck, Download, Plus, Loader2 } from "lucide-react";
import { api, fmtINR } from "../api";
import { getSession } from "../auth";
import { ActionBadge } from "../components/shared";

export default function CardMemberPortal() {
  const [cases, setCases] = useState<any[]>([]);
  const nav = useNavigate();
  const session = getSession();

  // The bearer token scopes this to the authenticated card member server-side.
  useEffect(() => {
    const load = () => api.get("/api/cases").then(r => setCases(r.cases)).catch(() => setCases([]));
    load();
    // A dispute filed moments ago is still being resolved in the background;
    // poll so the row moves to its decision without the customer refreshing.
    const t = setInterval(load, 4000);
    return () => clearInterval(t);
  }, []);

  const decided = cases.filter(c => c.decision_action);
  const refunds = decided.reduce((a, c) =>
    a + (c.decision_action === "AUTO_APPROVE" ? (c.amount_at_risk || c.amount_inr || 0) : 0), 0);

  return (
    <div className="page" style={{ maxWidth: 1000 }}>
      <div className="page-head">
        <div>
          <h1>My disputes</h1>
          <div className="sub">Track your disputes and understand each outcome in plain language.</div>
        </div>
        <div style={{ display: "flex", gap: 8 }}>
          <a className="btn btn-ghost btn-sm" href={api.reportUrl("/api/reports/disputes.csv")}>
            <Download size={13} /> Export my report (CSV)
          </a>
          <button className="btn btn-primary btn-sm" onClick={() => nav("/cardmember/new")}>
            <Plus size={13} /> File a dispute
          </button>
        </div>
      </div>

      <div className="metrics">
        <div className="metric dark"><div className="m-label"><Clock size={11} /> My disputes</div>
          <div className="m-value">{cases.length}</div><div className="m-sub">on your account</div></div>
        <div className="metric"><div className="m-label"><BadgeCheck size={11} /> Decided</div>
          <div className="m-value">{decided.length}</div><div className="m-sub">with full reasoning</div></div>
        <div className="metric"><div className="m-label"><Coins size={11} /> Refunds issued</div>
          <div className="m-value">{fmtINR(refunds)}</div><div className="m-sub">approved claims</div></div>
        {/* The 'Fairness' tile was removed. A customer wants to know what is
            happening to their money; a system that advertises its own fairness
            invites the question of why it needed saying. It is demonstrated by
            the counterfactual check in the case view, not asserted here. */}
      </div>

      <div className="panel">
        <table className="table">
          <thead><tr><th>Dispute</th><th>Merchant</th><th>Amount</th><th>Status</th><th></th></tr></thead>
          <tbody>
            {cases.map(c => (
              <tr key={c.id} onClick={() => nav(`/cardmember/case/${c.id}`)}>
                <td><div style={{ fontWeight: 650 }}>{c.case_no}</div><div className="cell-id">{(c.description || "").slice(0, 64)}…</div></td>
                <td>{c.merchant_name}</td>
                <td className="num">{fmtINR(c.amount_at_risk || c.amount_inr)}</td>
                <td>{c.decision_action
                      ? <ActionBadge action={c.decision_action} size="sm" />
                      : <span className="badge tone-blue"><Loader2 size={9} className="spin" /> Reviewing now</span>}</td>
                <td className="small muted">view →</td>
              </tr>
            ))}
            {cases.length === 0 && (
              <tr><td colSpan={5} className="muted" style={{ padding: 16 }}>
                No disputes on your account.{" "}
                <a href="#" onClick={e => { e.preventDefault(); nav("/cardmember/new"); }}>File one</a>.
              </td></tr>
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
}
