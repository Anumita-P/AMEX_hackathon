"""Who needs to be told what, and how they are told.

The product problem
-------------------
A dispute involves three parties who each need different things at different
moments, and until now none of them were told anything. The card member could
not see that their photograph was unusable until they went looking. The merchant
was never told which documents would satisfy the claim, or by when. The analyst
had to notice a new case by refreshing a list.

Every one of those moments is already known to the engine - the relevance gate
knows a photo failed, `collect` knows exactly which items are outstanding, the
decision engine knows when it escalated. This turns those into addressed
messages.

Two channels, one record
------------------------
Every notification is stored (so each party has a feed they can catch up on) and
optionally emailed. Storage is the source of truth: if SMTP is down, the message
still exists and the app still shows it. Email is best-effort on top, and a
failure to send is recorded on the notification rather than raised - a mail
outage must not fail a dispute.

Addressing is by ROLE plus SCOPE, never by an email address held in code, so it
inherits the same access rules as everything else: a merchant notification is
visible to that merchant and to analysts, and to nobody else.
"""
from __future__ import annotations

import uuid

from .. import db

# kind -> (audience, title template, whether it is worth an email)
KINDS = {
    "dispute_filed":        ("analyst",    "New dispute filed", True),
    "resolution_started":   ("card_member", "We've started reviewing your dispute", False),
    "evidence_needed":      ("merchant",   "Evidence required", True),
    # Two different messages that were sharing one title. Asking a customer for
    # a photograph they have not sent yet is not the same as telling them the
    # one they DID send cannot be used, and "We need a clearer photo" on a case
    # with no photo at all reads as a complaint about something that does not
    # exist.
    "evidence_needed_cm":   ("card_member", "Evidence needed from you", True),
    "better_photo_needed":  ("card_member", "We need a clearer photo", True),
    "decision_ready":       ("analyst",    "Case ready for your approval", True),
    "escalated":            ("analyst",    "Case escalated — needs your judgement", True),
    "outcome_card_member":  ("card_member", "Your dispute has been decided", True),
    "outcome_merchant":     ("merchant",   "A dispute against you has been decided", True),
}

SCHEMA = """
CREATE TABLE IF NOT EXISTS notifications (
  id TEXT PRIMARY KEY, dispute_id TEXT, kind TEXT, audience TEXT,
  card_member_id TEXT, merchant_id TEXT,
  title TEXT, body TEXT, created_at TEXT, read INTEGER DEFAULT 0,
  email_status TEXT, action_url TEXT
);
CREATE INDEX IF NOT EXISTS idx_notif_audience ON notifications(audience, read);
CREATE INDEX IF NOT EXISTS idx_notif_dispute ON notifications(dispute_id);
"""


def ensure_schema(conn) -> None:
    conn.executescript(SCHEMA)
    # Added after the fact; ALTER is the migration a prototype gets.
    cols = {r[1] for r in conn.execute("PRAGMA table_info(notifications)")}
    if "resolved" not in cols:
        conn.execute("ALTER TABLE notifications ADD COLUMN resolved INTEGER DEFAULT 0")
    conn.commit()


PORTAL_PATH = {"analyst": "/analyst", "merchant": "/merchant",
               "card_member": "/cardmember"}


def action_url_for(audience: str, dispute_id, explicit: str | None = None) -> str:
    """Where this alert should take its recipient.

    An explicit URL that already names a portal is honoured; the bare
    "/case/{id}" form that callers used is rewritten, because it 404s.
    """
    if explicit and not explicit.startswith("/case/"):
        return explicit
    return f"{PORTAL_PATH.get(audience, '/analyst')}/case/{dispute_id}"


def emit(conn, kind: str, dispute: dict, body: str, action_url: str | None = None,
         email: bool | None = None) -> dict:
    """Record a notification and, when it warrants one, send an email."""
    audience, title, email_default = KINDS.get(kind, ("analyst", kind, False))
    ensure_schema(conn)
    nid = f"N-{uuid.uuid4().hex[:10]}"
    row = {
        "id": nid, "dispute_id": dispute.get("id"), "kind": kind, "audience": audience,
        "card_member_id": dispute.get("card_member_id"),
        "merchant_id": dispute.get("merchant_id"),
        "title": title, "body": body, "created_at": db.now_iso(), "read": 0,
        "email_status": None,
        # Route by audience. Every caller was passing "/case/{id}", which is not
        # a route in the app - the portals live at /analyst/case, /merchant/case
        # and /cardmember/case - so every alert led nowhere.
        "action_url": action_url_for(audience, dispute.get("id"), action_url),
    }

    send = email_default if email is None else email
    if send:
        from . import mailer
        row["email_status"] = mailer.send(audience, title, body, dispute)

    conn.execute(
        "INSERT INTO notifications (id, dispute_id, kind, audience, card_member_id, "
        "merchant_id, title, body, created_at, read, email_status, action_url) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        tuple(row[k] for k in ("id", "dispute_id", "kind", "audience", "card_member_id",
                               "merchant_id", "title", "body", "created_at", "read",
                               "email_status", "action_url")))
    conn.commit()

    try:
        from ..observability import metrics
        metrics.notifications.labels(
            channel="email" if send else "in_app", audience=audience, kind=kind).inc()
    except Exception:
        pass
    return row


def resolve_for_item(conn, dispute_id: str, item: str) -> int:
    """Retire requests for an item once it has arrived.

    A request stays on screen until something retires it. Intake asked the card
    member for a damage photograph at 04:33:41; they uploaded it at 04:34:03; the
    alert was still sitting in their feed telling them to send it. Nothing was
    re-requesting anything - the notification simply outlived the need, and a
    stale ask is indistinguishable from a live one.
    """
    ensure_schema(conn)
    label = item.replace("_", " ")
    n = conn.execute(
        "UPDATE notifications SET read=1, resolved=1 "
        "WHERE dispute_id=? AND resolved=0 AND kind IN "
        "('evidence_needed','evidence_needed_cm','better_photo_needed') "
        "AND (body LIKE ? OR body LIKE ?)",
        (dispute_id, f"%{label}%", f"%{item}%")).rowcount
    conn.commit()
    return n


def feed(conn, actor, limit: int = 25) -> list[dict]:
    """Notifications this actor is entitled to see.

    Scoped in SQL, exactly like case access: an analyst sees everything, a
    merchant only their own, a card member only theirs. A notification body can
    name evidence and amounts, so it needs the same discipline as a case.
    """
    ensure_schema(conn)
    if actor.is_analyst:
        return db.q(conn, "SELECT * FROM notifications WHERE audience='analyst' "
                          "ORDER BY created_at DESC LIMIT ?", (limit,))
    if actor.is_merchant:
        return db.q(conn, "SELECT * FROM notifications WHERE audience='merchant' "
                          "AND merchant_id=? ORDER BY created_at DESC LIMIT ?",
                    (actor.merchant_id, limit))
    return db.q(conn, "SELECT * FROM notifications WHERE audience='card_member' "
                      "AND card_member_id=? ORDER BY created_at DESC LIMIT ?",
                (actor.card_member_id, limit))


def mark_read(conn, actor, notification_id: str) -> bool:
    ensure_schema(conn)
    allowed = {n["id"] for n in feed(conn, actor, limit=500)}
    if notification_id not in allowed:
        return False
    conn.execute("UPDATE notifications SET read=1 WHERE id=?", (notification_id,))
    conn.commit()
    return True
