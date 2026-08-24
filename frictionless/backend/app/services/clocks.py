"""When each party's evidence window actually starts.

Both clocks used to run from ``filed_at``, which is wrong twice over.

**The card member's clock.** Filing is not the same moment as being asked. In
between, intake classifies the dispute, maps the reason code and works out what
the case requires - and until that finishes nobody has been told what to send.
Running the window from filing charges the customer for the pipeline's own
thinking time and shows them a deadline they never had. It starts when the
request goes out.

**The merchant's clock.** It ran from filing too, so it was already ticking
while the case was waiting on the card member, and a customer who took most of
their window silently ate most of the merchant's. The merchant is asked to
rebut the card member's evidence, so their window starts when that evidence is
complete - the first moment there is something to answer.

Anchors live in ``ctx_json`` rather than in new columns: they are facts about
one dispute's progress, they are written once, and adding them needs no
migration on a database a demo machine already has.

Each anchor is stamped exactly once. A second upload must not restart a window
that is already running, or a party could hold a case open indefinitely by
re-sending the same file.
"""
from __future__ import annotations

from datetime import datetime, timezone

from .. import db

# Anchors, and the event each one records.
EVIDENCE_REQUESTED = "evidence_requested_at"          # starts the card member
CARD_MEMBER_COMPLETE = "card_member_completed_at"     # starts the merchant


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0) \
        .isoformat().replace("+00:00", "Z")


def read(dispute: dict) -> dict:
    ctx = db.jloads(dispute.get("ctx_json")) or {}
    clocks = ctx.get("clocks")
    return clocks if isinstance(clocks, dict) else {}


def get(dispute: dict, anchor: str) -> str | None:
    return read(dispute).get(anchor)


def stamp(conn, dispute_id: str, anchor: str, when: str | None = None) -> str | None:
    """Record an anchor, once. Returns the value in force afterwards.

    Idempotent by design: re-stamping would restart a window that is already
    running, which is the difference between a deadline and a suggestion.
    """
    row = db.q1(conn, "SELECT ctx_json FROM disputes WHERE id=?", (dispute_id,))
    if not row:
        return None
    ctx = db.jloads(row.get("ctx_json")) or {}
    clocks = ctx.get("clocks")
    if not isinstance(clocks, dict):
        clocks = {}
    if clocks.get(anchor):
        return clocks[anchor]
    clocks[anchor] = when or _now()
    ctx["clocks"] = clocks
    conn.execute("UPDATE disputes SET ctx_json=? WHERE id=?",
                 (db.jdumps(ctx), dispute_id))
    return clocks[anchor]


def note_card_member_complete(conn, dispute_id: str, state: dict) -> str | None:
    """Start the merchant's window the moment the card member has finished.

    ``state`` is an ``intake.readiness`` result, so "finished" means the same
    thing here as it does at the gate: every item owed by the card member is
    present AND was accepted. A rejected upload leaves the item outstanding, so
    this does not fire - which is the intended behaviour, because the merchant
    has nothing to answer yet.
    """
    cm = (state.get("parties") or {}).get("card_member") or {}
    if not cm.get("complete"):
        return None
    return stamp(conn, dispute_id, CARD_MEMBER_COMPLETE)
