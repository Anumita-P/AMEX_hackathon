import { Link } from "react-router-dom";
import {
  ArrowRight, User, Store, LayoutDashboard, Network, Brain, GitBranch, Download,
  Gauge, ShieldCheck, Scale, FileSearch, Gavel, MessageSquareText, Flag, Repeat,
} from "lucide-react";

const LAYERS: Array<[string, string, string, any]> = [
  ["0", "Knowledge Graph", "Relationship signals", Network],
  ["1", "Classification", "Dispute categorisation", Brain],
  ["2", "Evidence Mapping", "Requirements by type", GitBranch],
  ["3", "Collection", "Automatic gathering", Download],
  ["4", "Evidence Scoring", "Strength grading", Gauge],
  ["5", "Integrity", "Advisory checks", ShieldCheck],
  ["6", "Decision", "Fair weighting", Scale],
  ["7", "Reasoning", "Plain-language reasons", FileSearch],
  ["8", "Action", "Five outcomes", Gavel],
  ["9", "Feedback", "Continuous improvement", Repeat],
];

export default function Landing() {
  return (
    <div>
      <section className="hero">
        <div className="hero-inner">
          <h1>Resolve disputes in minutes, not weeks.</h1>
          <p className="h-sub">
            A clear, evidence-first path from dispute to decision — for card members,
            merchants, and analysts.
          </p>
          <div className="h-cta">
            <Link to="/analyst" className="btn btn-primary">Analyst console <ArrowRight size={14} /></Link>
            <Link to="/demo" className="btn" style={{ background: "var(--navy-900)", color: "#fff", border: "1px solid var(--navy-800)" }}>
              View a demo
            </Link>
          </div>
          <div className="h-pills">
            <span className="h-pill"><ShieldCheck size={13} color="#7cc4f5" /> Evidence first</span>
            <span className="h-pill"><Scale size={13} color="#7cc4f5" /> Fair decisions</span>
            <span className="h-pill"><MessageSquareText size={13} color="#7cc4f5" /> Transparent reasoning</span>
            <span className="h-pill"><Flag size={13} color="#7cc4f5" /> Human review when uncertain</span>
          </div>
        </div>
      </section>

      <div className="page">
        <div className="section-label">How a dispute is resolved</div>
        <div className="layer-strip mb">
          {LAYERS.map(([num, name, tech, Icon]) => (
            <div className="layer-card" key={num}>
              <div className="row spread"><span className="l-num">{num}</span><Icon size={14} color="var(--electric)" /></div>
              <div className="l-name">{name}</div>
              <div className="l-tech">{tech}</div>
            </div>
          ))}
        </div>

        <div className="section-label">One decision, three audiences</div>
        <div className="grid" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(260px, 1fr))" }}>
          <div className="panel panel-body portal-card" style={{ borderTopColor: "var(--electric)" }}>
            <h3><User size={15} color="var(--electric)" /> Card Member</h3>
            <p>Track your dispute, see the decision and refund, and understand why — in plain language.</p>
            <Link to="/cardmember" className="btn btn-ghost btn-sm">Card Member <ArrowRight size={12} /></Link>
          </div>
          <div className="panel panel-body portal-card" style={{ borderTopColor: "var(--pink)" }}>
            <h3><Store size={15} color="var(--pink)" /> Merchant</h3>
            <p>See the evidence against you, respond before the deadline, and submit representment.</p>
            <Link to="/merchant" className="btn btn-ghost btn-sm">Merchant <ArrowRight size={12} /></Link>
          </div>
          <div className="panel panel-body portal-card" style={{ borderTopColor: "var(--orchid)" }}>
            <h3><LayoutDashboard size={15} color="var(--orchid)" /> Analyst</h3>
            <p>Review every case with full evidence, reasoning, overrides, and a complete audit trail.</p>
            <Link to="/analyst" className="btn btn-ghost btn-sm">Analyst <ArrowRight size={12} /></Link>
          </div>
        </div>
      </div>
    </div>
  );
}
