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
  // The queue is worked from, not just looked at. A metric that names a number
  // and cannot show you which cases it counted is a poster, not a tool.
  const [queueFilter, setQueueFilter] = useState<string>("active");
  const [q, setQ] = useState("");
  const [sortKey, setSortKey] = useState<string>("filed_at");
  const [sortDir, setSortDir] = useState<1 | -1>(-1);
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
  // The category chart was labelled with prose names that did not match the
  // taxonomy anyone reads in the case view. The CODE is the identifier the
  // analyst, the merchant and the reason-code mapping all share.
  const typeData = (dist.by_type || []).map((r: any) => ({
    code: r.internal_type, n: r.n,
    label: `${r.internal_type} · ${CAT_NAMES[String(r.internal_type).slice(0, 2)] || ""}`,
  }));
  // Outcome mix per family: which kinds of dispute the engine can finish, and
  // which it keeps handing back. That is the question an ops lead actually has.
  const mixData = (() => {
    const by: Record<string, any> = {};
    for (const c of live) {
      const cat = String(c.internal_type || "").slice(0, 2);
      if (!cat) continue;
      by[cat] = by[cat] || { cat, name: CAT_NAMES[cat] || cat, auto: 0, escalated: 0, asked: 0, open: 0 };
      const a = c.decision_action;
      if (a === "AUTO_APPROVE" || a === "AUTO_DENY" || a === "REPRESENT") by[cat].auto++;
      else if (a === "ESCALATE_TO_ANALYST") by[cat].escalated++;
      else if (a === "REQUEST_MORE_EVIDENCE") by[cat].asked++;
      else by[cat].open++;
    }
    return Object.values(by);
  })();
  const resolutionData = (dist.resolution_time || []);
  const confData = ["pending", "<50", "50-60", "60-70", "70-80", "80-90", "90+"]
    .map(b => ({ bucket: b, n: dist.confidence_hist.find((x: any) => x.bucket === b)?.n || 0 }));
  const suspData = ["0-10", "10-20", "20-30", "30-40", "40-50", "50+ (flag)"]
    .map(b => ({ bucket: b, n: (dist.integrity_suspicion_hist || []).find((x: any) => x.bucket === b)?.n || 0 }));
  const trendData = (trend?.daily || []).slice().reverse();

  const AUTO = ["AUTO_APPROVE", "AUTO_DENY", "REPRESENT"];
  const pick = (f: string) => {
    setQueueFilter(prev => (prev === f ? "active" : f));
    setTimeout(() => document.getElementById("queue")?.scrollIntoView(
      { behavior: "smooth", block: "start" }), 60);
  };

  const FILTERS: Record<string, { label: string; test: (c: any) => boolean }> = {
    all:             { label: "Everything",              test: () => true },
    active:          { label: "Open cases",              test: c => c.status !== "RESOLVED" },
    escalated:       { label: "Escalated to analyst",    test: c => c.decision_action === "ESCALATE_TO_ANALYST" },
    auto_unreviewed: { label: "Auto-resolved · unreviewed",
                       test: c => AUTO.includes(c.decision_action) && c.review_state === "unreviewed" },
    auto_verified:   { label: "Auto-resolved · verified",
                       test: c => AUTO.includes(c.decision_action) && c.review_state === "verified" },
    auto_superseded: { label: "Auto-resolved · superseded",
                       test: c => AUTO.includes(c.decision_action) && c.review_state === "superseded" },
    asked:           { label: "Awaiting more evidence",  test: c => c.decision_action === "REQUEST_MORE_EVIDENCE" },
    collecting:      { label: "Still collecting",        test: c => !c.decision_action },
  };

  const needle = q.trim().toLowerCase();
  const queue = live
    .filter(c => (FILTERS[queueFilter] || FILTERS.active).test(c))
    .filter(c => !needle || [c.case_no, c.customer_name, c.merchant_name,
                             c.internal_type, c.reason_code, c.id]
      .some(v => String(v ?? "").toLowerCase().includes(needle)))
    .sort((a, b) => {
      const av = a[sortKey] ?? "", bv = b[sortKey] ?? "";
      if (typeof av === "number" && typeof bv === "number") return (av - bv) * sortDir;
      return String(av).localeCompare(String(bv)) * sortDir;
    });

  const sortBy = (k: string) => {
    if (k === sortKey) setSortDir(d => (d === 1 ? -1 : 1));
    else { setSortKey(k); setSortDir(-1); }
  };
  const arrow = (k: string) => (sortKey === k ? (sortDir === 1 ? " ▲" : " ▼") : "");

  return (
    <div className="page">
      <div className="page-head">
        <div>
          <h1>Operations Command Center</h1>
          <div className="sub">Dispute activity, outcomes, and review workload.</div>
          {/* Every figure on this page is a SQL aggregate over the disputes
              table - none of it is illustrative and none of it is generated
              for display. What it is not is production data, and the mix
              matters when reading any rate: a percentage computed over 10,000
              generated cases describes the generator as much as the engine.
              Stating the population is the difference between a real number
              and a trustworthy one. */}
          {s?.population && (
            <div className="sub" style={{ marginTop: 4, fontSize: 11, opacity: .8 }}>
              <b>MEASURED</b> — computed live from {Number(s.total_disputes).toLocaleString()} disputes:{" "}
              {Number(s.population.synthetic).toLocaleString()} generated · {Number(s.population.filed_in_app).toLocaleString()} filed
              through this app · {s.population.curated} curated. No production data.
            </div>
          )}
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
        {/* Every tile below is a filter. Clicking one scrolls to the queue
            showing exactly the cases it counted. */}
        <div className={`metric clickable ${queueFilter === "auto_unreviewed" ? "on" : ""}`}
             onClick={() => pick("auto_unreviewed")}>
          <div className="m-label"><Zap size={11} /> Auto-resolved, unreviewed</div>
          <div className="m-value">{(s.auto_unreviewed ?? 0).toLocaleString()}</div>
          <div className="m-sub">decided by the engine, no human yet</div></div>
        <div className={`metric clickable ${queueFilter === "auto_verified" ? "on" : ""}`}
             onClick={() => pick("auto_verified")}>
          <div className="m-label"><Zap size={11} /> Auto-resolved, verified</div>
          <div className="m-value">{(s.auto_verified ?? 0).toLocaleString()}</div>
          <div className="m-sub">
            {(s.auto_superseded ?? 0).toLocaleString()} superseded by an analyst</div></div>
        <div className={`metric clickable ${queueFilter === "escalated" ? "on" : ""}`}
             onClick={() => pick("escalated")}>
          <div className="m-label"><Flag size={11} /> Escalated</div>
          <div className="m-value">{s.escalated.toLocaleString()}</div>
          <div className="m-sub">{(s.escalated_unreviewed ?? 0).toLocaleString()} awaiting a decision</div></div>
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
          <div className="panel-head"><h3>Dispute types</h3><span className="hint">internal taxonomy code</span></div>
          <div style={{ padding: "8px 8px 2px" }}>
            <ResponsiveContainer width="100%" height={188}>
              <BarChart data={typeData} margin={{ top: 6, right: 10, left: -18, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#EDF1F6" />
                <XAxis dataKey="code" tick={AXIS} interval={0} angle={-40} textAnchor="end" height={52} />
                <YAxis tick={AXIS} />
                <Tooltip formatter={(v: any) => [v, "disputes"]}
                         labelFormatter={(c: any) =>
                           typeData.find((t: any) => t.code === c)?.label || c} />
                <Bar dataKey="n" name="disputes" fill="#12233D" radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* ---------- charts row 2 ---------- */}
      <div className="grid mt" style={{ gridTemplateColumns: "1fr 1fr 1fr" }}>
        {/* Evidence completeness was dropped: it restated a ratio already
            implied by every row's status, and answered no question anyone had.
            What an ops lead actually wants to know is WHICH KINDS of dispute
            the engine can finish and which it keeps handing back. */}
        <div className="panel">
          <div className="panel-head"><h3>What each family does</h3>
            <span className="hint">outcome mix by category</span></div>
          <div style={{ padding: "8px 8px 2px" }}>
            <ResponsiveContainer width="100%" height={164}>
              <BarChart data={mixData} margin={{ top: 6, right: 10, left: -18, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#EDF1F6" />
                <XAxis dataKey="cat" tick={AXIS} />
                <YAxis tick={AXIS} allowDecimals={false} />
                <Tooltip />
                <Legend wrapperStyle={{ fontSize: 10 }} />
                <Bar dataKey="auto" stackId="a" name="auto-resolved" fill="#0B8F6A" />
                <Bar dataKey="asked" stackId="a" name="more evidence" fill="#1677FF" />
                <Bar dataKey="escalated" stackId="a" name="escalated" fill="#C88719" />
                <Bar dataKey="open" stackId="a" name="still open" fill="#98A2B3" />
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

      {/* ---------- the queue, worked from ---------- */}
      <div className="panel mt" id="queue">
        <div className="panel-head">
          <h3><Hourglass size={13} /> Case queue</h3>
          <span className="hint">{queue.length} of {live.length} shown</span>
        </div>
        <div className="queue-controls">
          <input className="qsearch" value={q} placeholder="Search case, cardholder, merchant, type or reason code…"
                 onChange={e => setQ(e.target.value)} />
          <select className="qselect" value={queueFilter}
                  onChange={e => setQueueFilter(e.target.value)}>
            {Object.entries(FILTERS).map(([k, v]) =>
              <option key={k} value={k}>{v.label}</option>)}
          </select>
          {(queueFilter !== "active" || q) && (
            <button className="btn btn-ghost btn-sm"
                    onClick={() => { setQueueFilter("active"); setQ(""); }}>Clear</button>
          )}
        </div>
        {queue.length === 0
          ? <div className="panel-body muted">Nothing matches that filter.</div>
          : (
          <table className="table">
            <thead><tr>
              <th onClick={() => sortBy("case_no")} className="sortable">Case{arrow("case_no")}</th>
              <th onClick={() => sortBy("customer_name")} className="sortable">Parties{arrow("customer_name")}</th>
              <th onClick={() => sortBy("internal_type")} className="sortable">Type{arrow("internal_type")}</th>
              <th onClick={() => sortBy("amount_at_risk")} className="sortable">Amount{arrow("amount_at_risk")}</th>
              <th onClick={() => sortBy("filed_at")} className="sortable">Filed{arrow("filed_at")}</th>
              <th>Engine</th>
              <th onClick={() => sortBy("decision_action")} className="sortable">Recommendation{arrow("decision_action")}</th>
              <th onClick={() => sortBy("review_state")} className="sortable">Review{arrow("review_state")}</th>
            </tr></thead>
            <tbody>
              {queue.map((c: any) => (
                <tr key={c.id} onClick={() => nav(`/analyst/case/${c.id}`)}>
                  <td><div style={{ fontWeight: 650 }}>{c.case_no}</div>
                      <div className="cell-id">{c.id}</div></td>
                  <td><div>{c.customer_name}</div>
                      <div className="cell-id">vs {c.merchant_name}</div></td>
                  <td><div className="mono-cell">{c.internal_type || "—"}</div>
                      <div className="cell-id">{c.reason_code ? `Amex ${c.reason_code}` : ""}</div></td>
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
                  <td>
                    {c.review_state === "verified"
                      ? <span className="badge tone-green">verified</span>
                      : c.review_state === "superseded"
                        ? <span className="badge tone-amber">superseded</span>
                        : c.decision_action
                          ? <span className="badge">needs review</span>
                          : <span className="cell-id">—</span>}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>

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
