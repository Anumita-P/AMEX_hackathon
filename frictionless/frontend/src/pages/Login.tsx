import { useState } from "react";
import { Navigate, useLocation, useNavigate } from "react-router-dom";
import { Eye, EyeOff, ShieldCheck, Lock } from "lucide-react";
import { login, getSession, homeFor } from "../auth";

/* Deliberately NOT "demo123": that string appears in public breach corpora, so
   browsers raise a compromised-password warning on sign-in. Nothing real is at
   risk - these are synthetic accounts - but a breach banner during a demo reads
   as a security failure, and the warning is a fair signal to have listened to.
   Must match services/auth.py DEMO_PASSWORD. */
const DEMO_PASSWORD = "Frictionless#2026";

const DEMO_ACCOUNTS = [
  { label: "Card Member", email: "rahul@example.com" },
  { label: "Merchant", email: "electromart@example.com" },
  { label: "Analyst", email: "analyst@example.com" },
];

export default function Login() {
  const nav = useNavigate();
  const loc = useLocation() as any;
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [show, setShow] = useState(false);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [showDemo, setShowDemo] = useState(false);

  if (getSession()) return <Navigate to={homeFor(getSession()!.user.role)} replace />;

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(""); setBusy(true);
    try {
      const s = await login(email, password);
      nav(loc.state?.from || homeFor(s.user.role), { replace: true });
    } catch (err: any) {
      setError(err.message || "Unable to sign in");
    } finally { setBusy(false); }
  };

  return (
    <div className="login-wrap">
      <div className="login-card">
        <div className="login-brand"><span className="brand-mark"><ShieldCheck size={16} /></span></div>
        <h1>Sign in</h1>
        <p className="login-sub">Access your dispute workspace.</p>

        <form onSubmit={submit} className="login-form">
          <div className="field">
            <label htmlFor="email">Email address</label>
            <input id="email" type="email" autoComplete="username" required
                   value={email} onChange={e => setEmail(e.target.value)} placeholder="you@example.com" />
          </div>
          <div className="field">
            <label htmlFor="password">Password</label>
            <div className="pw-wrap">
              <input id="password" type={show ? "text" : "password"} autoComplete="current-password" required
                     value={password} onChange={e => setPassword(e.target.value)} placeholder="••••••••" />
              <button type="button" className="pw-toggle" onClick={() => setShow(s => !s)}
                      aria-label={show ? "Hide password" : "Show password"}>
                {show ? <EyeOff size={15} /> : <Eye size={15} />}
              </button>
            </div>
          </div>

          {error && <div className="notice warn" style={{ marginTop: 4 }}><div>{error}</div></div>}

          <button className="btn btn-primary login-cta" disabled={busy} type="submit">
            {busy ? "Signing in…" : "Sign in"}
          </button>

          <div className="login-row">
            <a className="login-link" href="#" onClick={e => e.preventDefault()}>Forgot password?</a>
            <button type="button" className="login-link" onClick={() => setShowDemo(s => !s)}>
              Demo accounts
            </button>
          </div>

          {showDemo && (
            <div className="demo-accounts">
              {DEMO_ACCOUNTS.map(a => (
                <button key={a.email} type="button" className="demo-account"
                        onClick={() => { setEmail(a.email); setPassword(DEMO_PASSWORD); }}>
                  <span>{a.label}</span><span className="mono">{a.email}</span>
                </button>
              ))}
              <div className="tiny muted">Password for all demo accounts: <span className="mono">{DEMO_PASSWORD}</span></div>
            </div>
          )}
        </form>

        <div className="login-secure"><Lock size={12} /> Your account is protected by secure sign-in.</div>
      </div>
    </div>
  );
}
