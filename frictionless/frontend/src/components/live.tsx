/* Live resolution, notifications, and evidence requests.

   These four components are the customer-facing half of a change that was,
   until now, only a backend one. Filing a dispute already started the engine
   (services/jobs.py) and the engine already knew exactly what evidence it was
   missing (engines/evidence_engine.collect) - but nothing on screen said so, so
   the product still looked like it waited for an analyst to press a button.

   Everything here reads state the backend already publishes. No component
   invents a stage, a percentage, or a requirement of its own. */
import { useEffect, useRef, useState } from "react";
import {
  Bell, CheckCircle2, Loader2, Upload, AlertTriangle, Clock, FileWarning,
  Hourglass, Info,
} from "lucide-react";
import { useNavigate } from "react-router-dom";

import { api } from "../api";
import { getSession, homeFor } from "../auth";

/* ------------------------------------------------------------------ *
 * 1. Live resolution progress
 * ------------------------------------------------------------------ */

/* The canonical stage list, mirroring services/pipeline.py `push(...)` titles.
   Two stages are conditional server-side (Evidence Quality runs only when there
   are images, Document Analysis only when there are documents), so the list is
   a superset and stages are matched by the title the backend reports. */
const STAGE_TITLES: Array<[string, string]> = [
  ["Classification", "Reading the complaint and categorising it"],
  ["Network Mapping", "Mapping to the card network's reason code"],
  ["Evidence Mapping", "Working out what this type of dispute requires"],
  ["Evidence Collection", "Gathering what is already on file"],
  ["Evidence Requested", "Telling both sides what to send, and by when"],
  ["Image Analysis", "Looking at the photographs"],
  ["Evidence Quality", "Checking the photographs are usable"],
  ["Document Analysis", "Reading the receipts and documents"],
  ["Evidence Scoring", "Weighing each piece of evidence"],
  ["Dispute Integrity", "Consistency checks — advisory only"],
  ["Fair-Weighted Decision", "Balancing both sides"],
  ["Explanation", "Writing the reasons in plain language"],
  ["Action", "Deciding the outcome"],
];

export interface Progress {
  dispute_id: string;
  status: string;            // queued | running | done | failed | not_started
  phase?: string;            // intake | assessment | all
  stage: string | null;
  stage_index: number;
  total_stages: number;
  progress: number;
  action: string | null;
  error: string | null;
  elapsed_s: number | null;
}

/** Poll resolution progress until it finishes. Stops polling on a terminal
    state so a finished case costs nothing to keep on screen. */
export function useResolutionProgress(disputeId: string | null, enabled = true) {
  const [progress, setProgress] = useState<Progress | null>(null);
  const timer = useRef<any>(null);

  useEffect(() => {
    if (!disputeId || !enabled) return;
    let cancelled = false;

    const tick = async () => {
      let next = 1200;
      try {
        const p = await api.get<Progress>(`/api/disputes/${disputeId}/progress`);
        if (cancelled) return;
        setProgress(p);
        // A finished INTAKE is not a finished case - it is a case waiting for
        // evidence, and a second job starts when that evidence lands. Stopping
        // here would freeze the screen at "review complete" for a dispute that
        // has not been reviewed. Only a decision ends the polling.
        const settled = (p.status === "done" && p.action) || p.status === "failed";
        if (settled) return;
        if (p.status === "done" && !p.action) next = 4000;   // parked, poll gently
      } catch {
        if (cancelled) return;
      }
      timer.current = setTimeout(tick, next);
    };
    tick();
    return () => { cancelled = true; clearTimeout(timer.current); };
  }, [disputeId, enabled]);

  return progress;
}

/** The engine working, shown to whichever party is watching.

    `tone="customer"` softens the language for a card member; the analyst and
    merchant see the engineering stage names, because those are the words they
    will have to defend in a review. */
export function LiveResolution({ disputeId, tone = "internal", onDone }:
  { disputeId: string; tone?: "customer" | "internal"; onDone?: (p: Progress) => void }) {

  const progress = useResolutionProgress(disputeId);
  const doneFired = useRef(false);

  useEffect(() => {
    if (progress && progress.status === "done" && !doneFired.current) {
      doneFired.current = true;
      onDone?.(progress);
    }
  }, [progress, onDone]);

  if (!progress) {
    return (
      <div className="live-card">
        <div className="live-head"><Loader2 size={13} className="spin" /> Connecting…</div>
      </div>
    );
  }

  if (progress.status === "not_started") return null;

  const running = progress.status === "queued" || progress.status === "running";
  const isIntake = progress.phase === "intake";
  // Intake finished but no decision: the case is parked waiting for evidence.
  const parked = progress.status === "done" && !progress.action;
  const currentTitle = progress.stage;
  const currentIdx = STAGE_TITLES.findIndex(([t]) => t === currentTitle);
  const pctDone = Math.round((progress.progress || 0) * 100);
  // Intake stops after the request stage; showing the weighing stages greyed
  // out would imply they were skipped rather than not yet due.
  const visible = (isIntake || parked)
    ? STAGE_TITLES.slice(0, 5) : STAGE_TITLES;

  const head = () => {
    if (running && isIntake) return <><Loader2 size={13} className="spin" /> {tone === "customer"
      ? "Working out what your dispute needs" : "Intake — classifying and requesting evidence"}</>;
    if (running) return <><Loader2 size={13} className="spin" /> {tone === "customer"
      ? "Weighing the evidence now" : "Assessment in progress"}</>;
    if (progress.status === "failed")
      return <><AlertTriangle size={13} /> Resolution could not complete</>;
    if (parked) return <><Clock size={13} /> {tone === "customer"
      ? "Waiting for evidence" : "Parked — evidence window open"}</>;
    return <><CheckCircle2 size={13} /> {tone === "customer"
      ? "Review complete" : "Assessed automatically"}</>;
  };

  const note = () => {
    if (progress.status === "failed") return progress.error;
    if (running && isIntake) return tone === "customer"
      ? "This started the moment you filed. We're identifying what would settle it."
      : "Intake runs on filing: classify, map the reason code, list requirements.";
    if (parked) return tone === "customer"
      ? "We've asked you and the merchant for specific evidence. Nothing is weighed until it arrives — or until the time to send it runs out."
      : "Assessment begins when both parties have supplied what was asked, or their windows close. Nothing is scored on an empty case.";
    if (running) return tone === "customer"
      ? "Every piece of evidence is being checked and weighed on its own."
      : "Weighing evidence: images, documents, scoring, integrity, decision.";
    return tone === "customer"
      ? "A decision is ready below, with the reasons behind it."
      : `Outcome: ${progress.action}. The case arrived already reasoned.`;
  };

  return (
    <div className="live-card">
      <div className="live-head">
        {head()}
        <span className="live-elapsed">
          {progress.elapsed_s != null ? `${progress.elapsed_s}s` : ""}
        </span>
      </div>

      <div className="live-bar">
        <div className={`live-fill ${parked ? "parked" : ""}`}
             style={{ width: `${parked ? 100 : pctDone}%` }} />
      </div>

      <div className="live-note">{note()}</div>

      <div className="live-stages">
        {visible.map(([title, blurb], i) => {
          // A stage counts as done once the engine has moved past it. Because
          // two stages are conditional, position is compared against the
          // CURRENTLY reported stage rather than a fixed index.
          const done = currentIdx >= 0 ? i < currentIdx : progress.status === "done";
          const isNow = i === currentIdx && running;
          const finished = progress.status === "done";
          return (
            <div key={title}
                 className={`live-stage ${finished || done ? "done" : isNow ? "now" : ""}`}>
              <span className="ls-dot">
                {(finished || done) ? <CheckCircle2 size={11} />
                  : isNow ? <Loader2 size={11} className="spin" /> : null}
              </span>
              <span className="ls-title">{tone === "customer" ? blurb : title}</span>
            </div>
          );
        })}
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------ *
 * 2. Evidence request — what this party still owes, and why
 * ------------------------------------------------------------------ */

/** Renders GET /api/cases/{id}/evidence-request, which is already scoped to the
    caller: a card member sees what THEY owe, a merchant what they owe.

    The `answers` field matters more than the item name. Asking someone for a
    "delivery_confirmation" is a demand; telling them it answers "was the parcel
    actually handed over?" is a request they can act on. */
export function EvidenceRequest({ caseId, onUploaded, refreshToken = 0 }:
  { caseId: string; onUploaded?: () => void; refreshToken?: number }) {

  const [req, setReq] = useState<any>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [msg, setMsg] = useState<string>("");
  // Once the window has closed, stop offering upload controls that
  // cannot succeed - an button that always fails is worse than none.
  // The server reports whether the window has expired, so the panel knows on
  // LOAD rather than after a failed attempt. Offering an upload button that is
  // certain to 409 is worse than showing none: the party tries, fails, and has
  // no idea whether the file or the deadline was the problem.
  const [uploadFailedClosed, setUploadFailedClosed] = useState(false);
  const closed = uploadFailedClosed || !!req?.deadline?.overdue;

  const load = () => api.get(`/api/cases/${caseId}/evidence-request`)
    .then(setReq).catch(() => setReq(null));

  // A dispute filed seconds ago has not been classified yet, so it requires
  // nothing yet and this panel renders nothing. It used to load once and stop
  // there - so the customer pressed send, saw no upload box, and had to leave
  // the page and come back before the engine's request appeared. Keep asking
  // until the case actually has requirements.
  useEffect(() => {
    let cancelled = false;
    let tries = 0;
    const tick = async () => {
      if (cancelled) return;
      try {
        const r = await api.get(`/api/cases/${caseId}/evidence-request`);
        if (cancelled) return;
        setReq(r);
        const settled = (r?.outstanding?.length ?? 0) > 0
          || (r?.supplied?.length ?? 0) > 0;
        if (!settled && tries++ < 40) setTimeout(tick, 2000);
      } catch {
        if (!cancelled && tries++ < 40) setTimeout(tick, 2000);
      }
    };
    tick();
    return () => { cancelled = true; };
  }, [caseId, refreshToken]);

  const upload = async (item: string, label: string, file: File) => {
    setBusy(item); setMsg("");
    try {
      const buf = await file.arrayBuffer();
      let bin = "";
      new Uint8Array(buf).forEach(b => { bin += String.fromCharCode(b); });
      await api.post("/api/evidence/upload", {
        dispute_id: caseId, filename: file.name, content_b64: btoa(bin),
        title: `${label} — ${file.name}`, item,
      });
      setMsg(`${label} received and stored encrypted. Re-running the review with it.`);
      // New evidence changes the answer, so the engine runs again. This is the
      // documented purpose of POST /api/disputes/{id}/resolve.
      await api.post(`/api/disputes/${caseId}/resolve`);
      await load();
      onUploaded?.();
    } catch (e: any) {
      // A closed response window is an ordinary, expected state - not a
      // malfunction - and it was reaching the screen as a raw
      // `409: {"detail":{"error":"response_window_closed",...}}`. Say what
      // happened in a sentence.
      const raw = String(e?.message ?? "");
      const m = raw.match(/\{[\s\S]*\}/);
      let friendly = "That file could not be stored. Please try again.";
      if (m) {
        try {
          const detail = (JSON.parse(m[0]).detail) ?? {};
          if (detail.message) friendly = detail.message;
        } catch { /* keep the generic message */ }
      }
      setMsg(friendly);
      setUploadFailedClosed(/response_window_closed/.test(raw));
    } finally { setBusy(null); }
  };

  if (!req) return null;
  if (req.complete && !req.supplied?.length) return null;

  // The analyst is not a party to the dispute. They did not provide any of this
  // and cannot be asked for it, so for them this panel is a record of what the
  // two SIDES sent, attributed, and read-only. Rendering the party view to them
  // produced "Evidence you provided" over a merchant's QC record, with an
  // upload button offering to file evidence as nobody in particular.
  const observer = req.audience === "analyst";
  const who = (owed: string) =>
    owed === "card_member" ? "Card member" : owed === "network" ? "Network" : "Merchant";

  return (
    <div className="panel mt">
      <div className="panel-head">
        {/* The heading has to be honest about which of the two states this is:
            a request for something outstanding, or a record of what arrived. */}
        <h3>
          {observer
            ? <><FileWarning size={13} /> Evidence from both parties</>
            : req.complete
              ? <><CheckCircle2 size={13} /> Evidence you provided</>
              : <><FileWarning size={13} /> What we still need from you</>}
        </h3>
        <span className="hint">{req.received} of {req.required} received</span>
      </div>
      <div className="panel-body">
        {/* routers/merchant.response_deadline_for returns `due`, not `date`. */}
        {req.deadline?.due && (
          <div className={`notice ${req.deadline.overdue ? "warn" : "info"}`}
               style={{ marginBottom: 10 }}>
            <Clock size={13} />
            <span>
              {/* timeLeft() reads the window in whatever unit it is actually
                  measured in. "0 of days left" was being shown to a card member
                  who had most of a three-minute window in hand, and it reads as
                  a closed door. */}
              {req.deadline.overdue
                ? <>The window for this closed on <b>{req.deadline.due}</b>. Anything you
                    send now is recorded, but the decision has already been taken on
                    the evidence that arrived in time.</>
                : <>Please send these by <b>{req.deadline.due}</b> — <b>{timeLeft(req.deadline)}</b>.</>}
            </span>
          </div>
        )}

        {req.outstanding?.length === 0 && (
          <div className="notice good"><CheckCircle2 size={13} />
            <span>{observer
              ? "Both parties have supplied everything the rules require."
              : "Everything we asked for has arrived. Nothing further is needed from you."}</span></div>
        )}

        {req.outstanding?.map((o: any) => (
          <div className="evreq" key={o.item}>
            <div className="evreq-main">
              <div className="evreq-label">
                {o.label}
                {o.critical && <span className="badge tone-amber" style={{ marginLeft: 7 }}>Required</span>}
              </div>
              {o.answers?.length > 0 && (
                <div className="evreq-why">Answers: {o.answers.join(" · ")}</div>
              )}
              {/* Present but unverified: say so, or re-uploading the same file
                  looks like the only thing on offer. */}
              {o.strengthens && (
                <div className="evreq-why">On file, {o.strengthens} — corroboration would settle it</div>
              )}
              {/* Sent, read, and not accepted. The sender believes this item is
                  already supplied, so the item name alone tells them nothing. */}
              {o.rejected && (
                <div className="evreq-why rejected-why">
                  <b>Not counted</b> — {o.rejected.detail}
                  {o.rejected.read_by && <em> (read by {o.rejected.read_by})</em>}
                </div>
              )}
            </div>
            {observer || closed
              ? <span className="evreq-owner">{closed
                  ? "window closed" : `awaited from ${who(o.owed_by)}`}</span>
              : (
                <label className={`btn btn-sm btn-primary ${busy === o.item ? "disabled" : ""}`}>
                  {busy === o.item ? <Loader2 size={12} className="spin" /> : <Upload size={12} />}
                  {busy === o.item ? " Uploading…" : o.rejected ? " Upload the right file" : " Upload"}
                  <input type="file" style={{ display: "none" }} disabled={busy === o.item}
                         onChange={e => {
                           const f = e.target.files?.[0];
                           if (f) upload(o.item, o.label, f);
                           e.target.value = "";
                         }} />
                </label>
              )}
          </div>
        ))}

        {req.supplied?.map((s: any) => (
          <div className={`evreq ${s.rejected ? "rejected" : "supplied"}`} key={s.item}>
            <div className="evreq-main">
              <div className="evreq-label">
                {s.rejected ? <AlertTriangle size={12} /> : <CheckCircle2 size={12} />} {s.label}
              </div>
              <div className="evreq-why">
                {s.rejected
                  ? <><b>Not counted</b> — {s.rejected.detail}</>
                  : <>{observer ? `Provided by ${who(s.owed_by)}` : "Received"} — {s.count} item{s.count === 1 ? "" : "s"}</>}
              </div>
            </div>
            {/* Anything supplied can be replaced. People attach the wrong file,
                and until now the only way to correct that was to not have done
                it - the item showed "Received" with no way to send another.
                The analyst is not a party and replaces nothing. */}
            {s.replaceable && !observer && (
              <label className={`btn btn-sm ${s.rejected ? "btn-primary" : "btn-ghost"} ${busy === s.item ? "disabled" : ""}`}>
                {busy === s.item ? <Loader2 size={12} className="spin" /> : <Upload size={12} />}
                {busy === s.item ? " Uploading…" : s.rejected ? " Upload the right file" : " Replace"}
                <input type="file" style={{ display: "none" }} disabled={busy === s.item}
                       onChange={e => {
                         const f = e.target.files?.[0];
                         if (f) upload(s.item, s.label, f);
                         e.target.value = "";
                       }} />
              </label>
            )}
          </div>
        ))}

        {req.critical_outstanding?.length > 0 && (
          <div className="notice warn mt"><AlertTriangle size={13} /><span>{req.note}</span></div>
        )}
        {msg && <div className={`notice ${closed ? "warn" : "info"} mt`}>
          <span>{msg}</span></div>}
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------ *
 * 3. Notification bell
 * ------------------------------------------------------------------ */

/** Role-scoped alerts, polled. The feed is scoped in SQL server-side
    (services/notifications.feed), so this component never filters by role -
    it renders whatever the caller is entitled to see and nothing else.

    This is what makes the three-portal demo legible: file as a card member,
    sign in as the analyst, and the alert is already waiting. */
export function NotificationBell() {
  const [items, setItems] = useState<any[]>([]);
  const [unread, setUnread] = useState(0);
  const [open, setOpen] = useState(false);
  const nav = useNavigate();
  const role = getSession()?.user.role;

  const load = () => api.get("/api/notifications")
    .then(r => { setItems(r.notifications || []); setUnread(r.unread || 0); })
    .catch(() => { /* signed out or offline — stay quiet */ });

  useEffect(() => {
    load();
    const t = setInterval(load, 5000);
    return () => clearInterval(t);
  }, []);

  const markRead = async (id: string) => {
    try { await api.post(`/api/notifications/${id}/read`); load(); } catch { /* ignore */ }
  };

  /* An alert about a case that cannot be opened from the alert is a dead end.
     The stored action_url is authoritative, but the viewer's own role is a
     safer source for the portal prefix than whatever was written at emit time. */
  const openCase = (n: any) => {
    markRead(n.id);
    setOpen(false);
    const home = role ? homeFor(role) : "";
    if (n.dispute_id) nav(`${home}/case/${n.dispute_id}`);
    else if (n.action_url) nav(n.action_url);
  };

  return (
    <div className="bell-wrap">
      <button className="nav-action" onClick={() => setOpen(o => !o)} aria-label="Notifications">
        <Bell size={13} />
        {unread > 0 && <span className="bell-count">{unread}</span>}
      </button>
      {open && (
        <div className="bell-panel">
          <div className="bell-head">
            Alerts
            <span className="hint">{unread} unread</span>
          </div>
          {items.length === 0 && <div className="bell-empty">Nothing yet.</div>}
          {items.map(n => (
            <button key={n.id} type="button"
                    className={`bell-item ${n.read ? "" : "unread"} ${n.resolved ? "done" : ""}`}
                    onClick={() => openCase(n)}>
              <div className="bell-title">
                {n.title}
                {/* A request that has since been answered. Left visible as
                    history, but never again mistaken for something still owed. */}
                {n.resolved ? <span className="bell-done">answered</span> : null}
              </div>
              <div className="bell-body">{n.body}</div>
              <div className="bell-meta">
                {(n.created_at || "").replace("T", " ").slice(0, 16)}
                {n.email_status && <> · email {n.email_status}</>}
                {n.dispute_id && <span className="bell-go">open case →</span>}
              </div>
            </button>
          ))}
        </div>
      )}
    </div>
  );
}

/* ------------------------------------------------------------------ *
 * 4. The wait: who owes what, and how long they have
 * ------------------------------------------------------------------ */

/** Renders GET /api/disputes/{id}/readiness — the state between filing and
    assessment.

    This screen exists because the engine now stops after intake. It has
    classified the dispute, worked out what would settle it, and asked both
    sides for exactly that. Showing "in progress" through that wait would be a
    lie; showing nothing would look broken. So it shows the truth: who is
    holding the case up, what they owe, and how long they have left.

    The two clocks are not the same kind of thing and are not presented as if
    they were. The merchant's window is a retrieved rule and carries the clause
    it came from; the card member's 24 hours is our own service policy. */

/** Remaining time in a unit that suits its size.
 *
 * `Math.round(hours_left)` renders a two-minute demo window as "0 hours left",
 * which reads as an expired deadline rather than an urgent one. */
function timeLeft(d: any): string {
  const secs = Math.max(0, d.seconds_left ?? 0);
  if (secs < 90) return `${secs} seconds left`;
  if (secs < 3 * 3600) return `${Math.floor(secs / 60)} minutes left`;
  if (d.hours_left < 48) return `${Math.max(0, Math.round(d.hours_left))} hours left`;
  return `${d.days_left} days left`;
}

export function EvidenceWindows({ disputeId, viewer = "analyst", onReady }:
  { disputeId: string; viewer?: "card_member" | "merchant" | "analyst";
    onReady?: () => void }) {

  const [state, setState] = useState<any>(null);
  const firedRef = useRef(false);

  useEffect(() => {
    let cancelled = false;
    const tick = async () => {
      try {
        const r = await api.get(`/api/disputes/${disputeId}/readiness`);
        if (cancelled) return;
        setState(r);
        if (r.may_assess && !firedRef.current) { firedRef.current = true; onReady?.(); }
        if (r.phase === "assessed") return;      // nothing left to wait for
      } catch { if (cancelled) return; }
      setTimeout(tick, 4000);
    };
    tick();
    return () => { cancelled = true; };
  }, [disputeId, onReady]);

  if (!state || state.phase === "assessed" || state.phase === "intake") return null;

  const label = (k: string) => (k === "card_member" ? "You" : "The merchant");
  const other = (k: string) => (k === "card_member" ? "The card member" : "The merchant");

  const order = viewer === "merchant"
    ? ["merchant", "card_member"] : ["card_member", "merchant"];

  return (
    <div className="panel mt">
      <div className="panel-head">
        <h3><Hourglass size={13} /> Evidence window</h3>
        <span className="hint">
          {state.may_assess ? "ready to assess" : `waiting on ${state.waiting_on.join(" + ").replace(/_/g, " ")}`}
        </span>
      </div>
      <div className="panel-body">
        <div className="notice info" style={{ marginBottom: 10 }}>
          <Info size={13} />
          <span>
            Nothing is scored until both sides have sent what was asked for, or
            their time runs out. {state.reason}.
          </span>
        </div>

        {order.map(key => {
          const p = state.parties[key];
          if (!p) return null;
          const mine = (viewer === "card_member" && key === "card_member")
                    || (viewer === "merchant" && key === "merchant");
          const d = p.deadline;
          const urgent = !p.complete && !d.expired && d.hours_left < 12;
          return (
            <div className={`window ${p.complete ? "done" : d.expired ? "over" : urgent ? "urgent" : ""}`}
                 key={key}>
              <div className="window-head">
                <span className="window-who">
                  {p.complete ? <CheckCircle2 size={12} />
                    : d.expired ? <AlertTriangle size={12} /> : <Clock size={12} />}
                  {mine ? label(key) : other(key)}
                </span>
                <span className="window-clock">
                  {p.complete ? "everything received"
                    : d.started === false ? "not started yet"
                    : d.expired ? `window closed ${d.due_date}`
                    : timeLeft(d)}
                </span>
              </div>

              <div className="window-sub">
                {p.complete
                  ? `All ${p.supplied.length} item(s) supplied.`
                  : d.expired
                    ? "The case will be weighed on what was actually sent."
                    : <>Still needed: <b>{p.outstanding.map((o: any) => o.label).join(", ")}</b></>}
              </div>

              {/* A party who sent the wrong file believes they have already
                  supplied it, so repeating the item name tells them nothing.
                  Say what arrived and what was wrong with it, while there is
                  still time to send the right one. */}
              {p.outstanding?.filter((o: any) => o.rejected).map((o: any) => (
                <div className="window-rejected" key={o.item}>
                  <AlertTriangle size={11} />
                  <span>
                    The <b>{o.label}</b> you sent was not counted — {o.rejected.detail}
                    {o.rejected.read_by && <em> (read by {o.rejected.read_by})</em>}
                  </span>
                </div>
              ))}

              <div className="window-basis">
                {d.window}{state.deadlines?.demo_windows && <b> · DEMO WINDOW</b>} · {key === "merchant"
                  ? (state.deadlines.merchant.citation
                      ? <>set by <b>{state.deadlines.merchant.citation}</b></>
                      : <>{state.deadlines.merchant.note}</>)
                  : <>Frictionless service policy — not an Amex regulation</>}
              </div>

              {key === "merchant" && state.deadlines.merchant.quote && (
                <div className="window-quote">“{state.deadlines.merchant.quote}”</div>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}
