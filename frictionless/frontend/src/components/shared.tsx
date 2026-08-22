import type { ReactNode } from "react";
import { Link, NavLink, useNavigate } from "react-router-dom";
import {
  LayoutDashboard, Store, User, PlaySquare, ShieldCheck, ShieldAlert, LogOut,
} from "lucide-react";
import { ACTION_META, pct } from "../api";
import { getSession, logout, homeFor } from "../auth";
import { NotificationBell } from "./live";

/* ---------------- session-aware navigation ---------------- */
export function Nav() {
  const nav = useNavigate();
  const session = getSession();
  const role = session?.user.role;

  const links: Array<{ to: string; icon: any; label: string }> = [];
  if (role === "analyst") {
    links.push({ to: "/analyst", icon: LayoutDashboard, label: "Analyst" });
    links.push({ to: "/demo", icon: PlaySquare, label: "Demo" });
  } else if (role === "merchant") {
    links.push({ to: "/merchant", icon: Store, label: "Merchant" });
  } else if (role === "card_member") {
    links.push({ to: "/cardmember", icon: User, label: "Card Member" });
  }

  return (
    <nav className="topnav">
      <Link to={session ? homeFor(role!) : "/"} className="brand" aria-label="Home">
        <span className="brand-mark"><ShieldCheck size={14} /></span>
      </Link>
      <div className="nav-links">
        {session && links.map(l => (
          <NavLink key={l.to} to={l.to} className={({ isActive }) => isActive ? "active" : ""}>
            <l.icon size={14} /> {l.label}
          </NavLink>
        ))}
      </div>
      <div className="nav-right">
        {session ? (
          <>
            <NotificationBell />
            <span className="user-chip">
              <span className="user-name">{session.user.display_name}</span>
              <span className="user-role">{role === "card_member" ? "Card Member" : role}</span>
            </span>
            <button className="nav-action" onClick={() => { logout(); nav("/login"); }}>
              <LogOut size={13} /> Sign out
            </button>
          </>
        ) : (
          <Link to="/login" className="nav-action"><User size={13} /> Sign in</Link>
        )}
      </div>
    </nav>
  );
}

/* ---------------- badges ---------------- */
export function ActionBadge({ action, size }: { action?: string | null; size?: "sm" }) {
  const meta = ACTION_META[action || "PENDING"] || ACTION_META.PENDING;
  return <span className={`badge tone-${meta.tone}`} style={size === "sm" ? { fontSize: 9.5 } : {}}>{meta.label}</span>;
}

export function BandBadge({ band }: { band?: string | null }) {
  const tone = band === "STRONG" ? "green" : band === "MODERATE" ? "amber" : band === "WEAK" ? "red" : "gray";
  return <span className={`badge tone-${tone}`}>{band || "—"}</span>;
}

export function IntegrityBadge({ score, flag }: { score?: number | null; flag?: number | null }) {
  if (flag) return <span className="badge tone-amber"><ShieldAlert size={10} /> Review recommended</span>;
  return null;
}

/* ---------------- small building blocks ---------------- */
export function FactRow({ k, v }: { k: string; v: ReactNode }) {
  return <div className="kv"><span className="k">{k}</span><span className="v">{v}</span></div>;
}

export function SectionLabel({ icon, children, style }: any) {
  return <div className="section-label" style={style}>{icon}{children}</div>;
}

/* ---------------- decision contribution rows ----------------
   Diverging horizontal bars around a centre line: + favours the
   card member (right, green), − favours the merchant (left, red). */
export function ContributionRows({ contributions }: { contributions: Record<string, any> }) {
  if (!contributions) return null;
  const rows = Object.entries(contributions).sort((a, b) => Math.abs(b[1].contribution) - Math.abs(a[1].contribution));
  const max = Math.max(...rows.map(([, c]) => Math.abs(c.contribution)), 0.01);
  return (
    <div>
      {rows.map(([dim, c]) => {
        const halfPct = Math.max(2, Math.abs(c.contribution) / max * 48);
        const pos = c.contribution > 0.002, neg = c.contribution < -0.002;
        return (
          <div className="crow" key={dim} title={`${c.note} · weight ${Math.round(c.weight * 100)}%`}>
            <div className="c-name">{dim.replace(/_/g, " ")} <span className="c-w">· {Math.round(c.weight * 100)}%</span></div>
            <div className="c-bar">
              {(pos || neg) && (
                <div className={`c-fill ${pos ? "cfill-pos" : "cfill-neg"}`}
                     style={{ width: `${halfPct}%` }} />
              )}
            </div>
            <div className="c-val">{c.contribution >= 0 ? "+" : ""}{c.contribution.toFixed(2)}</div>
          </div>
        );
      })}
    </div>
  );
}

/* ---------------- audit trail ---------------- */
export function AuditTrail({ events, limit = 14 }: { events: any[]; limit?: number }) {
  const ACTION_LABEL: Record<string, string> = {
    resolution_started: "Review started",
    classification_completed: "Dispute categorised",
    network_mapping_completed: "Network code mapped",
    evidence_mapping_completed: "Evidence requirements identified",
    evidence_collection_completed: "Evidence collected",
    image_analysed: "Image reviewed",
    evidence_scoring_completed: "Evidence assessed",
    integrity_check_completed: "Integrity check completed",
    decision_calculated: "Decision calculated",
    explanation_generated: "Explanation generated",
    action_issued: "Action issued",
    resolution_completed: "Resolution completed",
    merchant_response_submitted: "Merchant response received",
    decision_recalculated: "Decision recalculated",
    analyst_override: "Decision overridden by analyst",
    analyst_accept: "Analyst accepted recommendation",
    analyst_modify: "Analyst modified decision",
    analyst_escalate: "Analyst escalated",
    dispute_filed: "Dispute filed",
  };
  const shown = events.slice(-limit).reverse();
  return (
    <div>
      {shown.map((e) => (
        <div className="audit-row" key={e.id}>
          <span className="audit-ts mono">{(e.ts || "").slice(11, 19)}</span>
          <div style={{ minWidth: 0 }}>
            <div className="audit-act">{ACTION_LABEL[e.action] || e.action}</div>
            {e.reason && <div className="tiny muted">{e.reason}</div>}
          </div>
          <span className="audit-actor">{e.actor}</span>
        </div>
      ))}
      {events.length === 0 && <div className="muted small">No activity yet.</div>}
    </div>
  );
}

export function confidencePct(c: number | null | undefined) { return pct(c); }
