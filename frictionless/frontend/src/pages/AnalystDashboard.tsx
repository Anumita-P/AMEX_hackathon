import { useEffect, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import {
  BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, PieChart, Pie, Cell,
  CartesianGrid, AreaChart, Area, Legend,
} from "recharts";
import { BookOpen, Inbox, Zap, Flag, Store, Coins, ShieldAlert, Download, Hourglass, Loader2 } from "lucide-react";
import { api, fmtINR, pct, ACTION_META, statusLabel } from "../api";
import { ActionBadge } from "../components/shared";

const CAT_NAMES: Record<string, string> = {
  FR: "Fraud", NR: "Non-receipt", QD: "Quality / Description",
  BA: "Billing", AR: "Authorization", SP: "Services",
};
const PIE_COLORS = ["#0B8F6A", "#C83A3A", "#C88719", "#1677FF", "#98A2B3"];
const AXIS = { fontSize: 10, fill: "#98A2B3" };

export default function AnalystDashboard() {
  const [s, setS] = useState<any>(null);
  const [dist, setDist] = useState<any>(null);
  const [trend, setTrend] = useState<any>(null);
  const [cases, setCases] = useState<any[]>([]);
  const [feedback, setFeedback] = useState<any>(null);
  const [live, setLive] = useState<any[]>([]);
  const nav = useNavigate();

  useEffect(() => {
    api.get("/api/analytics/summary").then(setS);
    api.get("/api/analytics/distributions").then(setDist);
    api.get("/api/analytics/trend").then(setTrend);
    api.get("/api/cases?curated=true").then(r => setCases(r.cases));
    api.get("/api/feedback").then(setFeedback).catch(() => {});
    // The live queue. The dashboard used to list ONLY curated cases, so a
    // dispute a customer filed a minute ago existed in the alerts and nowhere
    // else - the analyst could be told about a case they could not open.
    const loadLive = () => api.get("/api/cases")
      .then(r => setLive(r.cases || [])).catch(() => {});
    loadLive();
    const t = setInterval(loadLive, 5000);
    return () => clearInterval(t);
  }, []);

  if (!s || !dist) return <div className="page muted">Loading command center…</div>;

  const actionData = dist.by_action.filter((r: any) => r.action !== "PENDING");
  const catData = dist.by_category.map((r: any) => ({ ...r, name: CAT_NAMES[r.category] || r.category }));
  const confData = ["pending", "<50", "50-60", "60-70", "70-80", "80-90", "90+"]
    .map(b => ({ bucket: b, n: dist.confidence_hist.find((x: any) => x.bucket === b)?.n || 0 }));
  const compData = ["<50", "50-66", "67-83", "84-99", "100"]
    .map(b => ({ bucket: b, n: (dist.completeness_hist || []).find((x: any) => x.bucket === b)?.n || 0 }));
  const suspData = ["0-10", "10-20", "20-30", "30-40", "40-50", "50+ (flag)"]
    .map(b => ({ bucket: b, n: (dist.integrity_suspicion_hist || []).find((x: any) => x.bucket === b)?.n || 0 }));
  const trendData = (trend?.daily || []).slice().reverse();

  return (
    <div className="page">
      <div className="page-head">
        <div>
          <h1>Operations Command Center</h1>
          <div className="sub">Dispute activity, outcomes, and review workload.</div>
        </div>
        <div className="row">
          <a className="btn btn-ghost" href={api.reportUrl("/api/reports/disputes.csv")}>
            <Download size={14} /> Export report (CSV)
          </a>
          {/* Evidence requirements are the setting that decides whether a
              dispute can auto-resolve. This is where they are checked
              against the published rulebook rather than trusted. */}
          <Link to="/analyst/rules" className="btn btn-ghost">
            <BookOpen size={14} /> Rulebook review
          </Link>
          <Link to="/demo" className="btn btn-run"><Zap size={14} /> Run Live Demo</Link>
        </div>
      </div>

      {/* ---------- compact metrics strip ---------- */}
      <div className="metrics">
        <div className="metric dark"><div className="m-label"><Inbox size={11} /> Total disputes</div>
          <div className="m-value">{s.total_disputes.toLocaleString()}</div>
          <div className="m-sub">{s.decided.toLocaleString()} decided</div></div>
        <div className="metric"><div className="m-label"><Zap size={11} /> Auto-resolved</div>
          <div className="m-value">{pct(s.auto_resolution_rate)}</div>
          <div className="m-sub">{s.auto_resolved.toLocaleString()} cases</div></div>
        <div className="metric"><div className="m-label"><Flag size={11} /> Escalated</div>
          <div className="m-value">{s.escalated.toLocaleString()}</div>
          <div className="m-sub">{pct(s.escalation_rate)} rate</div></div>
        <div className="metric"><div className="m-label"><Store size={11} /> Awaiting merchant</div>
          <div className="m-value">{s.awaiting_merchant.toLocaleString()}</div>
          <div className="m-sub">window open</div></div>
        <div className="metric"><div className="m-label"><Coins size={11} /> Amount at risk</div>
          <div className="m-value">{fmtINR(s.amount_at_risk_inr)}</div>
          <div className="m-sub">open disputes</div></div>
        {/* "Avg resolution" and "Analyst hours saved" were removed. Both were
            derived from an assumed 22 minutes per manual case - a number nobody
            measured, presented beside figures that are counted from the data.
            A dashboard that mixes the two teaches the reader to trust neither. */}
        <div className="metric"><div className="m-label"><ShieldAlert size={11} /> Integrity flags</div>
          <div className="m-value">{s.integrity_flags.toLocaleString()}</div>
          <div className="m-sub">advisory → review</div></div>
      </div>

      {/* ---------- charts row 1 ---------- */}
      <div className="grid" style={{ gridTemplateColumns: "1.35fr 1fr 1fr" }}>
        <div className="panel">
          <div className="panel-head"><h3>Disputes filed vs auto-resolved</h3><span className="hint">last 30 days</span></div>
          <div style={{ padding: "8px 8px 2px" }}>
            <ResponsiveContainer width="100%" height={188}>
              <AreaChart data={trendData} margin={{ top: 6, right: 10, left: -16, bottom: 0 }}>
                <defs>
                  <linearGradient id="gAll" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0%" stopColor="#1677FF" stopOpacity={0.18} /><stop offset="100%" stopColor="#1677FF" stopOpacity={0} />
                  </linearGradient>
                  <linearGradient id="gAuto" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0%" stopColor="#0B8F6A" stopOpacity={0.22} /><stop offset="100%" stopColor="#0B8F6A" stopOpacity={0} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="#EDF1F6" />
                <XAxis dataKey="day" tick={AXIS} tickFormatter={(d: string) => d.slice(5)} />
                <YAxis tick={AXIS} />
                <Tooltip />
                <Area dataKey="n" name="filed" stroke="#1677FF" fill="url(#gAll)" strokeWidth={1.8} />
                <Area dataKey="auto" name="auto-resolved" stroke="#0B8F6A" fill="url(#gAuto)" strokeWidth={1.8} />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>
        <div className="panel">
          <div className="panel-head"><h3>Resolution distribution</h3><span className="hint">five outcomes</span></div>
          <div style={{ padding: "4px 6px" }}>
            <ResponsiveContainer width="100%" height={192}>
              <PieChart>
                <Pie data={actionData} dataKey="n" nameKey="action" innerRadius={42} outerRadius={68} paddingAngle={2}>
                  {actionData.map((_: any, i: number) => <Cell key={i} fill={PIE_COLORS[i % PIE_COLORS.length]} />)}
                </Pie>
                <Tooltip formatter={(v: any, n: any) => [v, ACTION_META[n]?.label || n]} />
                <Legend formatter={(v: string) => <span style={{ fontSize: 10.5 }}>{ACTION_META[v]?.label || v}</span>} />
              </PieChart>
            </ResponsiveContainer>
          </div>
        </div>
        <div className="panel">
          <div className="panel-head"><h3>Dispute categories</h3><span className="hint">internal taxonomy</span></div>
          <div style={{ padding: "8px 8px 2px" }}>
            <ResponsiveContainer width="100%" height={188}>
              <BarChart data={catData} margin={{ top: 6, right: 10, left: -18, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#EDF1F6" />
                <XAxis dataKey="name" tick={AXIS} interval={0} angle={-18} textAnchor="end" height={40} />
                <YAxis tick={AXIS} />
                <Tooltip />
                <Bar dataKey="n" name="disputes" fill="#12233D" radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* ---------- charts row 2 ---------- */}
      <div className="grid mt" style={{ gridTemplateColumns: "1fr 1fr 1fr" }}>
        <div className="panel">
          <div className="panel-head"><h3>Evidence completeness</h3><span className="hint">% of required items collected</span></div>
          <div style={{ padding: "8px 8px 2px" }}>
            <ResponsiveContainer width="100%" height={164}>
              <BarChart data={compData} margin={{ top: 6, right: 10, left: -18, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#EDF1F6" />
                <XAxis dataKey="bucket" tick={AXIS} />
                <YAxis tick={AXIS} />
                <Tooltip />
                <Bar dataKey="n" name="cases" fill="#1677FF" radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
        <div className="panel">
          <div className="panel-head"><h3>Integrity signals</h3><span className="hint">suspicion score buckets</span></div>
          <div style={{ padding: "8px 8px 2px" }}>
            <ResponsiveContainer width="100%" height={164}>
              <BarChart data={suspData} margin={{ top: 6, right: 10, left: -18, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#EDF1F6" />
                <XAxis dataKey="bucket" tick={{ ...AXIS, fontSize: 9 }} />
                <YAxis tick={AXIS} />
                <Tooltip />
                <Bar dataKey="n" name="cases" fill="#C88719" radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
        <div className="panel">
          <div className="panel-head"><h3>Confidence distribution</h3><span className="hint">decision confidence</span></div>
          <div style={{ padding: "8px 8px 2px" }}>
            <ResponsiveContainer width="100%" height={164}>
              <BarChart data={confData} margin={{ top: 6, right: 10, left: -18, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#EDF1F6" />
                <XAxis dataKey="bucket" tick={AXIS} />
                <YAxis tick={AXIS} />
                <Tooltip />
                <Bar dataKey="n" name="cases" fill="#0B8F6A" radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* ---------- live queue: everything the engine is currently holding ---------- */}
      {(() => {
        const active = live.filter((c: any) => !c.curated && c.status !== "RESOLVED");
        const waiting = active.filter((c: any) => !c.decision_action);
        if (!active.length) return null;
        return (
          <div className="panel mt">
            <div className="panel-head">
              <h3><Hourglass size={13} /> Live queue</h3>
              <span className="hint">
                {active.length} active · {waiting.length} still collecting evidence
              </span>
            </div>
            <table className="table">
              <thead><tr>
                <th>Case</th><th>Parties</th><th>Amount</th><th>Filed</th>
                <th>Engine</th><th>Recommendation</th>
              </tr></thead>
              <tbody>
                {active.map((c: any) => (
                  <tr key={c.id} onClick={() => nav(`/analyst/case/${c.id}`)}>
                    <td><div style={{ fontWeight: 650 }}>{c.case_no}</div>
                        <div className="cell-id">{c.internal_type || "classifying…"}</div></td>
                    <td><div>{c.customer_name}</div>
                        <div className="cell-id">vs {c.merchant_name}</div></td>
                    <td className="num">{fmtINR(c.amount_at_risk || c.amount_inr)}</td>
                    <td className="small muted">{(c.filed_at || "").slice(0, 10)}</td>
                    <td>
                      {c.decision_action
                        ? <span className="badge tone-green">assessed</span>
                        : c.status === "AWAITING_EVIDENCE"
                          ? <span className="badge tone-amber">
                              <Hourglass size={9} /> {statusLabel(c.status)}
                            </span>
                          : <span className="badge tone-blue">
                              <Loader2 size={9} className="spin" /> {statusLabel(c.status)}
                            </span>}
                    </td>
                    <td><ActionBadge action={c.decision_action} size="sm" /></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        );
      })()}

      {/* ---------- tables row ---------- */}
      <div className="grid mt" style={{ gridTemplateColumns: "1.6fr 1fr" }}>
        <div className="panel">
          <div className="panel-head">
            <h3>Curated demo cases</h3>
            <Link to="/demo" className="btn btn-sm btn-ghost">Open demo selector</Link>
          </div>
          <table className="table">
            <thead><tr><th>Case</th><th>Parties</th><th>Amount</th><th>Type</th><th>Status</th></tr></thead>
            <tbody>
              {cases.map(c => (
                <tr key={c.id} onClick={() => nav(`/analyst/case/${c.id}`)}>
                  <td><div style={{ fontWeight: 650 }}>{c.case_no}</div><div className="cell-id">{c.internal_type || "pending"}</div></td>
                  <td><div>{c.customer_name}</div><div className="cell-id">vs {c.merchant_name}</div></td>
                  <td className="num">{fmtINR(c.amount_inr)}</td>
                  <td>{c.internal_type ? <span className="tag mono">{c.internal_type}</span> : <span className="tag">—</span>}</td>
                  <td><ActionBadge action={c.decision_action} size="sm" /></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div className="panel">
          <div className="panel-head"><h3>Feedback loop</h3><span className="hint">AI recommendation vs analyst final</span></div>
          <div className="panel-body wrap-scroll" style={{ maxHeight: 236, paddingTop: 8 }}>
            {feedback && feedback.records.length > 0 ? (
              <table className="table">
                <thead><tr><th>Case</th><th>AI</th><th>Analyst</th><th>Match</th></tr></thead>
                <tbody>
                  {feedback.records.map((r: any) => (
                    <tr key={r.id} onClick={() => nav(`/analyst/case/${r.dispute_id}`)}>
                      <td style={{ fontWeight: 650 }}>{r.case_no}</td>
                      <td><ActionBadge action={r.ai_action} size="sm" /></td>
                      <td><ActionBadge action={r.analyst_action} size="sm" /></td>
                      <td>{r.agreement ? <span className="badge tone-green">✓ agree</span> : <span className="badge tone-amber">adjusted</span>}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            ) : (
              <div className="small muted" style={{ lineHeight: 1.6 }}>
                No analyst decisions recorded yet in this session.<br />
                Accept / modify / override a case decision and it appears here — the learning
                loop stores every AI recommendation against the analyst's final call.
              </div>
            )}
            {feedback && feedback.total > 0 && (
              <div className="tiny muted mt-8">
                {feedback.total} records · analyst agreement {Math.round(feedback.agreement_rate * 100)}%
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
