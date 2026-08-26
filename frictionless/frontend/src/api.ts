import { getSession } from "./auth";

function authHeaders(extra?: Record<string, string>): Record<string, string> {
  const h: Record<string, string> = { ...(extra || {}) };
  const s = getSession();
  if (s?.token) h["Authorization"] = `Bearer ${s.token}`;
  return h;
}

export const api = {
  async get<T = any>(path: string): Promise<T> {
    const r = await fetch(path, { headers: authHeaders() });
    if (r.status === 401) { window.dispatchEvent(new Event("auth:unauthorized")); }
    if (!r.ok) throw new Error(`${r.status} ${await r.text()}`);
    return r.json();
  },
  async post<T = any>(path: string, body?: unknown): Promise<T> {
    const r = await fetch(path, {
      method: "POST",
      headers: authHeaders({ "Content-Type": "application/json" }),
      body: body === undefined ? undefined : JSON.stringify(body),
    });
    if (r.status === 401) { window.dispatchEvent(new Event("auth:unauthorized")); }
    if (!r.ok) {
      let detail = r.statusText;
      try { detail = JSON.stringify(await r.json()); } catch { /* ignore */ }
      throw new Error(`${r.status}: ${detail}`);
    }
    return r.json();
  },
  /** Absolute URL carrying the session token for authenticated downloads (CSV). */
  reportUrl(path: string): string {
    const s = getSession();
    if (!s?.token) return path;
    return path + (path.includes("?") ? "&" : "?") + "access_token=" + encodeURIComponent(s.token);
  },
};

export const fmtINR = (n: number | null | undefined) =>
  n == null ? "—" : "₹" + Math.round(n).toLocaleString("en-IN");

export const pct = (x: number | null | undefined, digits = 0) =>
  x == null ? "—" : `${(x * 100).toFixed(digits)}%`;

/* The merchant's response window is a rule, not a UI constant.

   This used to be `filed_at + 14 days`, computed here. Fourteen days appears
   nowhere in the regulations: Amex Merchant Regulations 5.5 sets twenty
   generally and ten where the merchant and the Card are both in India. The
   backend now retrieves it per dispute and puts it on the row, so the UI
   reports a deadline rather than inventing one. */
export function responseDeadline(row: any):
    { date: string; daysLeft: number; overdue: boolean; left: string } | null {
  if (!row?.response_due) return null;
  /* "10 days remaining" was shown to a merchant who had three minutes, because
     the number came from the filing date. The server now sends the real window
     from the clock service; a window measured in minutes has to be READ in
     minutes, or the countdown is decorative. */
  const secs = row.response_seconds_left;
  const left =
    typeof secs !== "number" ? `${row.response_days_left} days remaining`
    : secs <= 0 ? "window closed"
    : secs < 3600 ? `${Math.max(1, Math.round(secs / 60))} min remaining`
    : secs < 172800 ? `${Math.round(secs / 3600)} hours remaining`
    : `${Math.round(secs / 86400)} days remaining`;
  return {
    date: row.response_due,
    daysLeft: row.response_days_left,
    overdue: !!row.response_overdue,
    left,
  };
}

/* Human-readable case status labels (the product surface never shows raw
   workflow enums such as MERCHANT_WINDOW). */
export const STATUS_LABEL: Record<string, string> = {
  FILED: "Filed",
  CLASSIFIED: "Categorised",
  EVIDENCE_GATHERED: "Evidence gathered",
  AWAITING_EVIDENCE: "Waiting for evidence",
  MERCHANT_WINDOW: "Response window open",
  REQUESTED_EVIDENCE: "Evidence requested",
  DECIDED: "Decided",
  ESCALATED: "In human review",
  RESOLVED: "Resolved",
};
export const statusLabel = (s?: string | null) => (s && STATUS_LABEL[s]) || s || "—";

export const ACTION_META: Record<string, { label: string; tone: string }> = {
  AUTO_APPROVE: { label: "Auto-Approve", tone: "green" },
  AUTO_DENY: { label: "Auto-Deny", tone: "red" },
  REPRESENT: { label: "Represent", tone: "red" },
  REQUEST_MORE_EVIDENCE: { label: "Request Evidence", tone: "amber" },
  ESCALATE_TO_ANALYST: { label: "Escalate to Analyst", tone: "blue" },
  PENDING: { label: "Pending", tone: "gray" },
};
