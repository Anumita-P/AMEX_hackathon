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

export const RESPONSE_WINDOW_DAYS = 14;   // merchant response window per design doc

export function responseDeadline(filedAt: string | null): { date: string; daysLeft: number } | null {
  if (!filedAt) return null;
  const filed = new Date(filedAt);
  if (isNaN(filed.getTime())) return null;
  const deadline = new Date(filed.getTime() + RESPONSE_WINDOW_DAYS * 86400000);
  const daysLeft = Math.ceil((deadline.getTime() - Date.now()) / 86400000);
  return { date: deadline.toISOString().slice(0, 10), daysLeft };
}

/* Human-readable case status labels (the product surface never shows raw
   workflow enums such as MERCHANT_WINDOW). */
export const STATUS_LABEL: Record<string, string> = {
  FILED: "Filed",
  CLASSIFIED: "Categorised",
  EVIDENCE_GATHERED: "Evidence gathered",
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
