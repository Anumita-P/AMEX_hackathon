/* Session management for the authenticated product experience.

   Login -> token + profile (role + scoped ids) stored locally. The API client
   attaches the token as a bearer header; the backend derives the actor from it. */

export interface SessionUser {
  user_id: string;
  role: "analyst" | "merchant" | "card_member";
  display_name: string;
  merchant_id: string | null;
  card_member_id: string | null;
  email?: string;
}
export interface Session { token: string; user: SessionUser; }

const KEY = "frictionless.session.v1";

export function getSession(): Session | null {
  try {
    const raw = localStorage.getItem(KEY);
    return raw ? (JSON.parse(raw) as Session) : null;
  } catch { return null; }
}

export function setSession(s: Session) {
  localStorage.setItem(KEY, JSON.stringify(s));
}

export function clearSession() {
  localStorage.removeItem(KEY);
}

export function isAuthenticated(): boolean {
  return !!getSession();
}

export async function login(email: string, password: string): Promise<Session> {
  const r = await fetch("/api/auth/login", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ email, password }),
  });
  if (!r.ok) {
    let detail = "Incorrect email or password";
    try { detail = (await r.json()).detail || detail; } catch { /* keep default */ }
    throw new Error(detail);
  }
  const s = (await r.json()) as Session;
  setSession(s);
  return s;
}

export function logout() { clearSession(); }

export function homeFor(role: string): string {
  if (role === "merchant") return "/merchant";
  if (role === "card_member") return "/cardmember";
  return "/analyst";
}
