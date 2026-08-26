"""Asking a party for evidence, from either the analyst or the pipeline.

Both can ask, and the party on the other end should not be able to tell which
did. Before this existed the two paths behaved differently: the pipeline named
its items and started a window, while an analyst pressing "request more
evidence" set the case to RESOLVED, told nobody, named nothing, and gave no
window at all - the one path where a human was making the decision was the one
path the parties could not act on.

What one request does, whoever makes it:

  * names the items, per party, from the evidence vocabulary
  * puts the case back in AWAITING_EVIDENCE so the upload panel reopens
  * opens a NEW window for each party asked (clocks.open_round), because a
    party cannot be held to a deadline for evidence nobody had requested yet
  * notifies each party with the item names and the time they have
  * writes an audit entry naming the requester

Items must exist in the evidence vocabulary. "Send more evidence" is not a
request anyone can act on, and neither is a typo.
"""
from __future__ import annotations

from .. import db
from . import audit, clocks, notifications

PARTIES = ("card_member", "merchant")


def vocabulary() -> set[str]:
    """Every evidence item name the system knows how to ask for."""
    from .. import config
    rules = config.evidence_rules() or {}
    names: set[str] = set()
    for spec in (rules.get("rules") or {}).values():
        for entry in (spec or []):
            if isinstance(entry, dict) and entry.get("item"):
                names.add(entry["item"])
            elif isinstance(entry, str):
                names.add(entry)
    # Aliases are a list of equivalent-name groups, not a mapping: a merchant
    # QC record is the same evidence whether the rule calls it
    # merchant_qc_record or merchant_packaging_qc, and an analyst may reasonably
    # type either.
    for family in (rules.get("item_alias_families") or []):
        names.update(family or [])
    return names


def _window_text(block: dict) -> str:
    secs = block.get("seconds_left")
    if isinstance(secs, int) and secs > 0:
        if secs < 3600:
            return f"{max(1, round(secs / 60))} minute(s)"
        if secs < 86400:
            return f"{round(secs / 3600, 1)} hour(s)"
        return f"{round(secs / 86400)} day(s)"
    return block.get("window") or "the remaining window"


def open_request(conn, case_id: str, wanted: dict[str, list[str]], by: str,
                 note: str | None = None) -> dict:
    """Ask one or both parties for named evidence and start their windows."""
    dispute = db.q1(conn, "SELECT * FROM disputes WHERE id=?", (case_id,))
    if not dispute:
        raise ValueError("unknown dispute")

    known = vocabulary()
    cleaned: dict[str, list[str]] = {}
    for party in PARTIES:
        items = [i.strip() for i in (wanted.get(party) or []) if i and i.strip()]
        unknown = [i for i in items if i not in known]
        if unknown:
            raise ValueError(
                f"unknown evidence item(s) for {party}: {', '.join(sorted(unknown))}")
        if items:
            cleaned[party] = items
    if not cleaned:
        raise ValueError("name at least one evidence item for at least one party")

    for party, items in cleaned.items():
        clocks.open_round(conn, case_id, party, items, by=by, note=note)

    conn.execute("UPDATE disputes SET status='AWAITING_EVIDENCE' WHERE id=?", (case_id,))
    conn.commit()

    dispute = db.q1(conn, "SELECT * FROM disputes WHERE id=?", (case_id,)) or dispute
    from ..engines import deadlines
    ctx = db.jloads(dispute.get("ctx_json")) or {}
    dl = deadlines.for_dispute(dispute, ctx)

    out = {"case_id": case_id, "requested_by": by, "note": note or "", "parties": {}}
    for party, items in cleaned.items():
        pretty = ", ".join(i.replace("_", " ") for i in items)
        block = dl["card_member"] if party == "card_member" else dl["merchant"]
        left = _window_text(block)
        body = (f"We need {pretty}. Please upload within {left} "
                f"(by {block['due_date']}).")
        if note:
            body += f" Note from the reviewer: {note}"
        notifications.emit(
            conn,
            "evidence_needed_cm" if party == "card_member" else "evidence_needed",
            dispute, body, action_url=f"/case/{case_id}")
        out["parties"][party] = {"items": items, "due": block["due"],
                                 "seconds_left": block["seconds_left"]}

    audit.log(conn, by, "evidence_requested", "dispute", case_id,
              after={"wanted": cleaned, "note": note or ""},
              reason="A named evidence request; each party asked gets a fresh window")
    conn.commit()
    return out
