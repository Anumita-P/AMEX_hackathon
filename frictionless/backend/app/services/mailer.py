"""Email delivery over SMTP, with an outbox that always works.

Configuration (in .env, git-ignored):

    SMTP_HOST, SMTP_PORT, SMTP_USER, SMTP_PASSWORD, SMTP_FROM
    MAIL_OVERRIDE_TO   route every message to one address instead

`MAIL_OVERRIDE_TO` is how a non-production system should handle mail. Every
message goes to that one address regardless of which party it was addressed to,
with the intended recipient preserved in the headers and the body. It means one
inbox receives the card member's, the merchant's and the analyst's mail, so all
three can be demonstrated without owning three mailboxes - and, more
importantly, it makes it impossible to accidentally email a real person because
a demo account happened to carry a real-looking address.

Keep real addresses in .env, never in the account table: that table is source
code, and source code gets shared, pushed, and eventually made
public.

Mailtrap is the intended target for a demo: it accepts everything and shows the
messages in a web inbox, so mail can be demonstrated without sending anything to
a real person. Any SMTP server works.

Why there is always an outbox
-----------------------------
Every message is written to a local outbox regardless of whether SMTP is
configured or reachable. Three reasons: a demo should not depend on the venue's
wifi; exactly what would have been sent can be read back without needing an
inbox; and a mail outage must never fail a dispute. Sending is best-effort on
top of a record that already exists.

Recipient addresses come from the demo account table rather than from anything
a caller passes in, so this cannot be turned into an open relay by a crafted
request.
"""
from __future__ import annotations

import json
import os
import smtplib
import threading
from email.message import EmailMessage
from pathlib import Path

from .. import config

OUTBOX = config.DATA_DIR / "outbox.jsonl"


def _cfg() -> dict | None:
    host = os.environ.get("SMTP_HOST")
    if not host:
        return None
    return {
        "host": host,
        "port": int(os.environ.get("SMTP_PORT", "587")),
        "user": os.environ.get("SMTP_USER"),
        "password": os.environ.get("SMTP_PASSWORD"),
        "sender": os.environ.get("SMTP_FROM", "disputes@frictionless.example"),
    }


# Hosts that will not accept mail without credentials. Mailtrap is the one this
# project ships pointing at, and an unauthenticated connection to it fails at
# AUTH, after the outbox row has already been written.
_NEEDS_CREDENTIALS = ("mailtrap.io", "sendgrid.net", "mailgun.org", "postmarkapp.com")


def delivery_status() -> dict:
    """Whether mail can actually be delivered, and if not, exactly what is missing.

    ``is_configured`` used to be true as soon as SMTP_HOST was set, which said
    "configured" about a server the app had no credentials for. Every message
    was written to the outbox and every send failed at AUTH - silently, because
    sending is best-effort on top of a record that already exists. The interface
    reported smtp_configured: true while nothing had ever left the machine.
    """
    cfg = _cfg()
    if cfg is None:
        return {"configured": False, "can_send": False,
                "reason": "SMTP_HOST is not set. Messages are recorded in the "
                          "outbox and nothing is sent."}
    host = (cfg.get("host") or "").lower()
    needs_auth = any(h in host for h in _NEEDS_CREDENTIALS)
    missing = [k.upper() for k in ("user", "password") if not cfg.get(k)]
    if needs_auth and missing:
        return {
            "configured": True, "can_send": False, "host": cfg["host"],
            "reason": (f"{cfg['host']} requires credentials and "
                       f"SMTP_{' and SMTP_'.join(missing)} "
                       f"{'is' if len(missing) == 1 else 'are'} empty. Messages "
                       f"are recorded in the outbox; none are delivered."),
        }
    return {"configured": True, "can_send": True, "host": cfg["host"]}


def is_configured() -> bool:
    """True only when mail can actually be delivered, not merely addressed."""
    return delivery_status()["can_send"]


def _recipient(audience: str, dispute: dict) -> str | None:
    """Resolve an address from the account table, never from caller input."""
    from .auth import DEMO_ACCOUNTS

    override = os.environ.get("MAIL_OVERRIDE_TO")
    if override:
        return override
    key = {"card_member": "card_member_id", "merchant": "merchant_id"}.get(audience)
    if key is None:
        acc = next((a for a in DEMO_ACCOUNTS if a["role"] == "analyst"), None)
        return acc["email"] if acc else None
    wanted = dispute.get(key)
    acc = next((a for a in DEMO_ACCOUNTS
                if a["role"] == audience and a.get(key) == wanted), None)
    return acc["email"] if acc else None


def _intended_for(audience: str, dispute: dict) -> str | None:
    """Who this would have gone to without the override — kept for the record."""
    from .auth import DEMO_ACCOUNTS
    key = {"card_member": "card_member_id", "merchant": "merchant_id"}.get(audience)
    if key is None:
        acc = next((a for a in DEMO_ACCOUNTS if a["role"] == "analyst"), None)
        return acc["email"] if acc else None
    acc = next((a for a in DEMO_ACCOUNTS
                if a["role"] == audience and a.get(key) == dispute.get(key)), None)
    return acc["email"] if acc else None


def _record(entry: dict) -> None:
    OUTBOX.parent.mkdir(parents=True, exist_ok=True)
    with OUTBOX.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")


SMTP_TIMEOUT = float(os.environ.get("SMTP_TIMEOUT", "10"))


def send(audience: str, subject: str, body: str, dispute: dict) -> str:
    """Best-effort send. Returns a status string; never raises."""
    to = _recipient(audience, dispute)
    intended = os.environ.get("MAIL_OVERRIDE_TO") and _intended_for(audience, dispute)
    entry = {"to": to, "intended_for": intended, "audience": audience,
             "subject": subject, "body": body,
             "dispute_id": dispute.get("id"), "at": __import__("datetime").datetime.now(
                 __import__("datetime").timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}

    if to is None:
        entry["status"] = "no_recipient"
        _record(entry)
        return "no_recipient"

    cfg = _cfg()
    if cfg is None:
        entry["status"] = "outbox_only"
        _record(entry)
        return "outbox_only"

    msg = EmailMessage()
    msg["Subject"] = f"[Frictionless] {subject}"
    msg["From"] = cfg["sender"]
    msg["To"] = to
    if intended and intended != to:
        # Say plainly who it was for, so a redirected inbox is never confusing.
        msg["X-Intended-For"] = intended
        msg["X-Audience"] = audience
    msg.set_content(
        (f"[Demo routing: addressed to the {audience.replace('_', ' ')} "
         f"({intended}); delivered here because MAIL_OVERRIDE_TO is set.]\n\n"
         if intended and intended != to else "")
        + f"{body}\n\n"
        f"Dispute {dispute.get('case_no') or dispute.get('id')}\n"
        f"This is a synthetic demonstration system. No real account is affected.\n")
    # The outbox is written NOW, delivery is attempted in the background.
    #
    # This used to be one blocking call inside the resolution pipeline, and an
    # SMTP handshake against an unreachable server sits on its 10-second
    # timeout: two notifications at the end of intake stalled every filing for
    # twenty seconds, and the customer watched a spinner while the system waited
    # on a mail server. Nothing about a decision should depend on whether email
    # is reachable, so nothing about a decision waits for it now.
    entry["status"] = "queued"
    _record(entry)

    def _deliver() -> None:
        try:
            with smtplib.SMTP(cfg["host"], cfg["port"], timeout=SMTP_TIMEOUT) as smtp:
                smtp.starttls()
                if cfg["user"]:
                    smtp.login(cfg["user"], cfg["password"] or "")
                smtp.send_message(msg)
            status = "sent"
        except Exception as exc:
            # A mail failure is recorded, never raised: the dispute proceeds.
            status = f"failed: {type(exc).__name__}"
        _record({**entry, "status": status, "delivery": "async"})

    threading.Thread(target=_deliver, daemon=True,
                     name=f"mail-{dispute.get('id')}").start()
    return entry["status"]


def outbox(limit: int = 50) -> list[dict]:
    if not OUTBOX.exists():
        return []
    lines = OUTBOX.read_text(encoding="utf-8").splitlines()[-limit:]
    out = []
    for line in reversed(lines):
        try:
            out.append(json.loads(line))
        except Exception:
            pass
    return out
