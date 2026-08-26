"""The evidence-collection gate that sits between filing and assessment.

Why the pipeline no longer runs on filing
-----------------------------------------
It used to. A dispute was filed and the full twelve-stage pipeline ran
immediately - which meant it scored an empty case. There was nothing to weigh:
no photograph from the card member, no QC record or delivery proof from the
merchant, because neither had been asked yet. The engine did the only honest
thing available to it and escalated for want of evidence, every single time.

That is not automation, it is a formality. A real issuer opens a case, tells
both sides exactly what they must produce and by when, waits, and only then
weighs what arrived.

So resolution is now two phases:

  1. INTAKE, on filing - classify, map to the network reason code, work out
     what this type of dispute requires, record what is already on file, and
     tell each party what they owe and by when. Then stop.

  2. ASSESSMENT, when the evidence is in - analyse images and documents, score
     every item, run integrity checks, decide, explain, act.

This module owns the decision to move from one to the other.

A deadline is as good as delivery
---------------------------------
Waiting forever is not an option either: a merchant who ignores the request
cannot hold a customer's money hostage by silence. Assessment therefore begins
when each side has EITHER supplied everything asked of it OR run out of time.
A party that let the clock run out is assessed on what they did send, and the
burden-of-proof rules already in the decision engine do the rest.
"""
from __future__ import annotations

from .. import db

# Requirements owed by someone who is not a party to the dispute - the carrier's
# delivery scan, the issuer's authorisation record - are materialised from
# records the system already holds. They are never a reason to keep a case
# waiting, because no human has been asked for them.
PARTY_SOURCES = ("card_member", "merchant")


def _ctx(dispute: dict) -> dict:
    ctx = db.jloads(dispute.get("ctx_json")) or {}
    ctx.setdefault("network", dispute.get("network") or "AMEX")
    ctx.setdefault("jurisdiction", "IN")
    return ctx


def ensure_intake(conn, dispute_id: str) -> dict:
    """Make sure intake has run, so requirements and deadlines are knowable.

    A dispute filed through the API always has this already. A SEEDED one does
    not: build_db writes curated cases straight into the tables, so they arrive
    with no `internal_type` and therefore no answer to "what does this case
    require?". Anything that needs readiness has to establish that first, and
    unpaced, because a caller is waiting.
    """
    dispute = db.q1(conn, "SELECT * FROM disputes WHERE id=?", (dispute_id,))
    if not dispute:
        return {}
    if dispute.get("internal_type"):
        return dispute
    from . import pipeline
    pipeline.run_pipeline_sync(conn, dispute_id, phase="intake", pace=False)
    return db.q1(conn, "SELECT * FROM disputes WHERE id=?", (dispute_id,))


def readiness(conn, dispute: dict) -> dict:
    """What each party still owes, how long they have left, and whether the
    assessment phase may begin.

    Pure read: it decides nothing and writes nothing. `advance` acts on it.
    """
    from ..engines import deadlines, evidence_engine

    internal_type = dispute.get("internal_type") or ""
    # Same ruleset the decision used: the one in force when it was filed.
    # Includes anything an analyst or a second pipeline pass has since asked
    # for, so the gate waits on it too.
    required = (evidence_engine.required_for_dispute(dispute)
                if internal_type else [])
    rows = db.q(conn, "SELECT * FROM evidence WHERE dispute_id=?", (dispute["id"],))
    for r in rows:
        r["data"] = db.jloads(r["data_json"])
        # The gate has to see the document engine's verdict, or a file that was
        # thrown out still counts as delivered and the party is asked for "more
        # evidence" with nothing named.
        r["ai_analysis"] = db.jloads(r["ai_analysis_json"])
    collection = evidence_engine.collect(required, rows) if required else {
        "missing": [], "available": [], "required_count": 0, "available_count": 0}

    ctx = _ctx(dispute)
    dl = deadlines.for_dispute(dispute, ctx)

    parties = {}
    for party in PARTY_SOURCES:
        outstanding = [m for m in collection["missing"]
                       if (m.get("source") or "merchant") == party]
        supplied = [a for a in collection["available"]
                    if (a.get("source") or "merchant") == party]
        clock = dl["card_member" if party == "card_member" else "merchant"]
        parties[party] = {
            "outstanding": [{
                "item": m["item"], "label": m["item"].replace("_", " "),
                "kind": m.get("kind"), "critical": bool(m.get("critical")),
                "answers": m.get("answers") or [],
                # Present only when something WAS sent for this item and was not
                # accepted. Carries the reader's sentence, so the request says
                # what went wrong instead of repeating the item name.
                "rejected": m.get("rejected"),
            } for m in outstanding],
            "supplied": [{"item": a["item"], "label": a["item"].replace("_", " "),
                          "count": len(a.get("evidence") or [])} for a in supplied],
            "complete": not outstanding,
            # Losing by default is reserved for failing to supply something
            # ESSENTIAL. `complete` counts every optional extra too, and using
            # it for the deadline verdict denied a card member whose only gap
            # was a courier receipt she had no reason to hold, on a case whose
            # essential evidence - her statement and the refund confirmation -
            # was all present.
            "critical_outstanding": [o["item"] for o in outstanding
                                     if o.get("critical")],
            "deadline": clock,
            # Either condition releases this party's hold on the case.
            "settled": (not outstanding) or clock["expired"],
        }

    may_assess = all(p["settled"] for p in parties.values())
    waiting_on = [name for name, p in parties.items() if not p["settled"]]

    # The merchant's clock only starts once the card member's evidence is in, so
    # a card member who lets their own window lapse would otherwise leave the
    # case waiting forever on a countdown that never began. Their failure is
    # already decisive - the claim is theirs to substantiate - so the case is
    # ready to be weighed the moment their window closes incomplete.
    cm = parties.get("card_member") or {}
    if cm.get("deadline", {}).get("expired") and not cm.get("complete"):
        may_assess = True
        waiting_on = []

    if not internal_type:
        reason = "not classified yet — intake has not run"
        may_assess = False
    elif may_assess:
        late = [n for n, p in parties.items()
                if not p["complete"] and p["deadline"]["expired"]]
        reason = ("evidence complete on both sides" if not late else
                  f"deadline passed for {', '.join(late)} — assessing on what arrived")
    else:
        reason = "waiting for " + " and ".join(
            f"{n.replace('_', ' ')} ({len(parties[n]['outstanding'])} item(s), "
            f"{_time_left(parties[n]['deadline'])} left)" for n in waiting_on)

    return {
        "dispute_id": dispute["id"],
        "status": dispute.get("status"),
        "phase": ("assessed" if dispute.get("decision_action")
                  else "awaiting_evidence" if internal_type else "intake"),
        "parties": parties,
        "deadlines": dl,
        "may_assess": may_assess,
        "waiting_on": waiting_on,
        "reason": reason,
        "required_count": collection.get("required_count", 0),
        "available_count": collection.get("available_count", 0),
    }


def advance(conn, dispute_id: str, *, force: bool = False) -> dict:
    """Start assessment if the case is ready. Safe to call as often as you like.

    Called after every evidence upload and every merchant response, and by the
    deadline sweep. `force` is the analyst's override - they may always decide
    to weigh a case now.
    """
    from . import jobs

    dispute = db.q1(conn, "SELECT * FROM disputes WHERE id=?", (dispute_id,))
    if not dispute:
        return {"started": False, "reason": "unknown dispute"}
    if dispute.get("decision_action") and not force:
        return {"started": False, "reason": "already assessed"}

    # An assessment already under way is not a reason to queue another. The
    # sweep runs on a timer and every upload calls in here, so without this the
    # same case is "started" once a minute and the audit trail fills with it.
    running = jobs.status(dispute_id)
    if running and running["status"] in ("queued", "running") \
            and running.get("phase") == "assessment":
        return {"started": False, "reason": "assessment already in progress",
                "job": running}

    dispute = ensure_intake(conn, dispute_id) or dispute
    state = readiness(conn, dispute)

    # The merchant's window opens the moment the card member's side is complete,
    # and `advance` is called after every upload, so this is the first point at
    # which that becomes true. Stamped before the readiness verdict is acted on
    # so the merchant's clock is running from the same instant the gate saw.
    from . import clocks
    if clocks.note_card_member_complete(conn, dispute_id, state):
        conn.commit()
        dispute = db.q1(conn, "SELECT * FROM disputes WHERE id=?", (dispute_id,)) or dispute
        state = readiness(conn, dispute)

    if not (state["may_assess"] or force):
        return {"started": False, "reason": state["reason"], "readiness": state}

    from . import audit
    audit.log(conn, "system", "assessment_started", "dispute", dispute_id,
              after={"reason": "analyst forced" if force and not state["may_assess"]
                     else state["reason"]},
              reason="Evidence collection closed; weighing the case")
    conn.commit()
    job = jobs.start(dispute_id, phase="assessment")
    return {"started": True, "reason": state["reason"], "job": job, "readiness": state}


# How long to leave between nudges to the same party on the same case. Six
# hours is right for a 24-hour window and absurd for a two-minute one - it
# would let the whole demo window pass with a single reminder - so under demo
# windows the interval scales to the window instead.
REMINDER_INTERVAL_HOURS = 6


def _reminder_interval_seconds() -> float:
    from ..engines import deadlines
    if deadlines.demo_windows():
        # Roughly three nudges across the shorter of the two windows.
        return max(15.0, min(deadlines.card_member_seconds(),
                             deadlines.merchant_seconds()) / 3.0)
    return REMINDER_INTERVAL_HOURS * 3600.0


def _time_left(clock: dict) -> str:
    """Say the remaining time in a unit that suits its size.

    "0 hours left" is what a two-minute window looks like when the only unit is
    hours, and it reads as an expired deadline rather than an urgent one.
    """
    if not clock.get("started"):
        return "no time counted yet — your window has not started"
    secs = max(0, int(clock.get("seconds_left") or 0))
    if secs < 90:
        return f"{secs} seconds"
    if secs < 3 * 3600:
        return f"{secs // 60} minutes"
    if clock.get("hours_left", 0) < 48:
        return f"{clock['hours_left']:.0f} hours"
    return f"{clock.get('days_left', 0)} days"


def _recently_reminded(conn, dispute_id: str, party: str) -> bool:
    from datetime import datetime, timedelta, timezone
    kind = "better_photo_needed" if party == "card_member" else "evidence_needed"
    cutoff = (datetime.now(timezone.utc)
              - timedelta(seconds=_reminder_interval_seconds())).isoformat()
    row = db.q1(conn, "SELECT created_at FROM notifications WHERE dispute_id=? "
                      "AND kind=? ORDER BY created_at DESC LIMIT 1",
                (dispute_id, kind))
    return bool(row and (row["created_at"] or "") > cutoff)


def remind(conn, dispute: dict, state: dict | None = None) -> list[str]:
    """Nudge whoever is still holding the case up, with the clock and the list.

    Returns the parties reminded. Deliberately says what is missing and how long
    is left - a reminder that says only "action required" makes the recipient
    hunt for the request, which is how deadlines get missed.
    """
    from . import notifications

    state = state or readiness(conn, dispute)
    reminded = []
    for party, p in state["parties"].items():
        if p["complete"] or p["deadline"]["expired"]:
            continue
        # A reminder repeated every sweep is not a reminder, it is noise, and it
        # trains the recipient to ignore the channel. One per party per window.
        if _recently_reminded(conn, dispute["id"], party):
            continue
        items = ", ".join(o["label"] for o in p["outstanding"][:4])
        clock = p["deadline"]
        left = _time_left(clock)
        # A party who sent the wrong file needs to be told THAT, not just the
        # item name again - they already believe they have supplied it.
        rejected = [o for o in p["outstanding"] if o.get("rejected")]
        why = ""
        if rejected:
            r = rejected[0]["rejected"]
            why = (f" The {rejected[0]['label']} you sent was not accepted: "
                   f"{r.get('detail')}")
        kind = "better_photo_needed" if party == "card_member" else "evidence_needed"
        notifications.emit(
            conn, kind, dispute,
            f"Still needed: {items}.{why} You have {left} left.",
            action_url=f"/case/{dispute['id']}")
        reminded.append(party)
    conn.commit()
    return reminded


def sweep(conn) -> dict:
    """Move every waiting case that is now ready, and remind the rest.

    Idempotent, so it can run on a timer and on demand.
    """
    rows = db.q(conn, "SELECT * FROM disputes WHERE decision_action IS NULL "
                      "AND status IN ('AWAITING_EVIDENCE','REQUESTED_EVIDENCE')")
    started, reminded = [], []
    for d in rows:
        state = readiness(conn, d)
        if state["may_assess"]:
            if advance(conn, d["id"])["started"]:
                started.append(d["id"])
        else:
            reminded.extend(f"{d['id']}:{p}" for p in remind(conn, d, state))
    return {"checked": len(rows), "started": started, "reminded": reminded}
