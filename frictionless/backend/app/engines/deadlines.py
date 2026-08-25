"""How long each party has to produce evidence, and where that number comes from.

Why this is not two constants
-----------------------------
The merchant's window is a rule, not a product decision. American Express
publishes it in Merchant Regulations §5.5 "Chargebacks and Inquiries Response
Timeframe", and the figure is not one number: §5.5a says twenty (20) days,
§5.5c reduces it to ten (10) days where both the merchant and the Card are in
India, §5.5b to five (5) in Argentina, §5.5d to five (5) for certain EEA/UK
claims. Hard-coding "20" would be wrong for this deployment and silently wrong
for a reader who assumed it had been checked.

So the number is RETRIEVED, per dispute, from the rule corpus that is already
indexed - the same point-in-time index the reasoning engine cites - and the
clause it came from is carried alongside it. Every deadline the product shows
can be traced to the sentence that set it.

The card member's window is different in kind and is labelled as such. No Amex
regulation obliges a cardholder to produce photographs within a day; 24 hours is
OUR service policy, chosen because condition evidence decays (packaging is
thrown away, damaged goods are returned) and because a dispute that waits on a
customer for a fortnight is not "frictionless". It is presented as a house rule
with no citation, because inventing one would be a lie.
"""
from __future__ import annotations

import os
import re
from datetime import datetime, timedelta, timezone

# Side effect: loads .env, where the demo window settings live.
from .. import config as _config           # noqa: F401

# The card member's window. A product policy, deliberately uncited.
CARD_MEMBER_HOURS = 24

# Demo windows, in seconds. A live demonstration cannot wait 24 hours to show
# what happens when a deadline passes, and "expiry" is the most important
# behaviour in the product: it is what stops one party freezing a dispute by
# saying nothing. Off by default - a real deployment gets 24h and the retrieved
# merchant window - and the UI states plainly which regime is in force, so a
# two-minute clock can never be mistaken for the policy.
# Read at call time, not import time: a test (and an operator) must be able to
# switch regimes without reimporting the module, and an import-time constant
# silently bakes in whatever .env happened to say when the process started.
def demo_windows() -> bool:
    return os.environ.get("DEMO_DEADLINES", "0").lower() in ("1", "true", "yes")


def card_member_seconds() -> int:
    return int(os.environ.get("CARD_MEMBER_WINDOW_SECONDS", "120"))


def merchant_seconds() -> int:
    return int(os.environ.get("MERCHANT_WINDOW_SECONDS", "180"))


def rerequest_seconds() -> int:
    """Window given to a party who has just been asked for something new.

    The same length for both sides, because the two are being asked the same
    kind of thing: produce one named document you have not been asked for
    before. The asymmetry in the first-round windows exists because the two
    parties are doing different jobs - the card member is describing what
    happened, the merchant is rebutting it - and that distinction does not
    apply to a follow-up.
    """
    return int(os.environ.get("RE_REQUEST_WINDOW_SECONDS", "180"))


def _describe(seconds: int) -> str:
    if seconds % 60 == 0 and seconds < 3600:
        return f"{seconds // 60} minutes"
    if seconds < 60:
        return f"{seconds} seconds"
    return f"{round(seconds / 3600, 1)} hours"

# Used only when the rule corpus cannot be reached. §5.5a is the general case,
# so it is the safe direction to fail in: it gives the merchant MORE time than
# the India clause, never less.
FALLBACK_MERCHANT_DAYS = 20

# "within twenty (20) days" / "within 10 days" / "five (5) days"
_DAYS = re.compile(r"(?:within\s+)?(?:[a-z]+\s+)?\((\d{1,3})\)\s*days|"
                   r"within\s+(\d{1,3})\s*days", re.I)

# Clause -> the jurisdiction it applies to. Ordered most specific first; the
# general clause is the fallthrough.
_JURISDICTION_HINTS = (
    ("IN", ("india",)),
    ("AR", ("argentina",)),
    ("GB", ("eea", "united kingdom", " uk ")),
)

RETRIEVAL_QUERY = ("chargeback and inquiry response timeframe, you must respond "
                   "in writing within days")


def _clauses(text: str) -> list[tuple[str, int, str]]:
    """Split a retrieved passage into (jurisdiction, days, sentence).

    §5.5 is a lettered list where each item may carry its own figure, so the
    passage has to be read clause by clause. Taking the first number in the
    chunk would return 20 for an Indian merchant whose actual limit is 10.
    """
    out: list[tuple[str, int, str]] = []
    # Split on the lettered markers ("a.", "b.") while keeping sentences intact.
    parts = re.split(r"(?m)^\s*([a-h])\.\s", text)
    segments = parts[1:] if len(parts) > 1 else [text]
    # re.split with a capture group interleaves marker, body, marker, body...
    bodies = segments[1::2] if len(parts) > 1 else segments
    for body in bodies:
        m = _DAYS.search(body)
        if not m:
            continue
        days = int(m.group(1) or m.group(2))
        low = body.lower()
        juris = "ANY"
        for code, needles in _JURISDICTION_HINTS:
            if any(n in low for n in needles):
                juris = code
                break
        out.append((juris, days, " ".join(body.split())[:300]))
    return out


def merchant_window(ctx: dict) -> dict:
    """Days the merchant has to respond, and the clause that says so.

    ``ctx`` carries ``txn_ts`` (the transaction date selects the edition of the
    rules in force), ``jurisdiction`` and ``network``.
    """
    jurisdiction = (ctx.get("jurisdiction") or "IN").upper()
    result = {
        "days": FALLBACK_MERCHANT_DAYS,
        "basis": "fallback",
        "citation": None, "quote": None, "section": None,
        "page": None, "source_id": None, "source_url": None,
        "note": ("Rule corpus unavailable; falling back to the general 20-day "
                 "response window. This is the longer figure, so no merchant is "
                 "given less time than the regulations allow."),
    }
    try:
        from ..rag.factory import get_rule_index
        index = get_rule_index()
        if index is None:
            return result
        hits = index.search(RETRIEVAL_QUERY, k=4,
                            as_of=(ctx.get("txn_ts") or "")[:10] or None,
                            jurisdiction=jurisdiction,
                            network=ctx.get("network", "AMEX"))
    except Exception:
        return result

    for h in hits:
        clauses = _clauses(h["text"])
        if not clauses:
            continue
        specific = next((c for c in clauses if c[0] == jurisdiction), None)
        general = next((c for c in clauses if c[0] == "ANY"), None)
        chosen = specific or general
        if not chosen:
            continue
        juris, days, quote = chosen
        result.update({
            "days": days,
            "basis": "retrieved",
            "applies_to": juris,
            "citation": h["citation"],
            "quote": quote,
            "section": h["section"],
            "page": h["page"],
            "source_id": h["source_id"],
            "source_url": h.get("canonical_url"),
            "effective_from": h.get("effective_from"),
            "note": (f"Retrieved from the rulebook in force on the transaction "
                     f"date. {'Jurisdiction-specific clause' if specific else 'General clause'} "
                     f"for {juris}."),
        })
        return result
    return result


def _iso(dt: datetime) -> str:
    return dt.replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _parse(ts: str | None) -> datetime:
    if not ts:
        return datetime.now(timezone.utc)
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except Exception:
        return datetime.now(timezone.utc)


def for_dispute(dispute: dict, ctx: dict | None = None,
                window: dict | None = None) -> dict:
    """Both parties' evidence deadlines for one dispute.

    Each window runs from the event that starts it, not from filing:

      card member  starts when the request goes out (intake finished)
      merchant     starts when the card member's evidence is complete

    Filing remains the fallback anchor for either clock that has not been
    started yet, so a case always has an answer to "how long is left?".
    """
    from ..services import clocks

    ctx = ctx or {}
    filed = _parse(dispute.get("filed_at"))
    now = datetime.now(timezone.utc)

    # A caller listing a whole portal retrieves the window once for the
    # batch; it is the same clause for every case in one jurisdiction.
    mw = window or merchant_window(ctx)
    cm_anchor_raw = clocks.get(dispute, clocks.EVIDENCE_REQUESTED)
    m_anchor_raw = clocks.get(dispute, clocks.CARD_MEMBER_COMPLETE)

    # A later re-request supersedes the original anchor for that party. Without
    # this, an analyst asking for a new document on day 19 of a 20-day window
    # would be giving the merchant one day to find it.
    cm_round = clocks.latest_round(dispute, "card_member")
    m_round = clocks.latest_round(dispute, "merchant")
    if cm_round:
        cm_anchor_raw = cm_round["at"]
    if m_round:
        m_anchor_raw = m_round["at"]

    cm_from = _parse(cm_anchor_raw) if cm_anchor_raw else filed
    m_from = _parse(m_anchor_raw) if m_anchor_raw else filed

    demo = demo_windows()
    if demo:
        cm_secs = rerequest_seconds() if cm_round else card_member_seconds()
        m_secs = rerequest_seconds() if m_round else merchant_seconds()
        cm_due = cm_from + timedelta(seconds=cm_secs)
        m_due = m_from + timedelta(seconds=m_secs)
        cm_window = _describe(cm_secs)
        m_window = _describe(m_secs)
    else:
        cm_due = cm_from + timedelta(hours=CARD_MEMBER_HOURS)
        m_due = m_from + timedelta(days=mw["days"])
        cm_window = f"{CARD_MEMBER_HOURS} hours"
        m_window = f"{mw['days']} days"

    # The merchant is not on the clock until there is something to answer.
    # Showing them a countdown that started before the card member's evidence
    # arrived is how the window gets eaten by the other party's delay.
    # A re-request starts the merchant's clock even if the card member never
    # completed: they have been asked for something specific and the window
    # for THAT is running.
    m_started = bool(m_anchor_raw)
    m_starts_on = ("the moment more evidence was requested" if m_round else
                   "the moment the card member's evidence is complete")
    cm_starts_on = ("the moment more evidence was requested" if cm_round else
                    "the moment the evidence request was issued")

    def block(due: datetime, started: bool = True) -> dict:
        remaining = due - now
        secs = int(remaining.total_seconds())
        return {
            "due": _iso(due),
            "due_date": due.strftime("%Y-%m-%d"),
            "seconds_left": secs,
            "hours_left": round(secs / 3600, 1),
            "days_left": max(0, (due.date() - now.date()).days),
            # A window that has not started cannot have run out.
            "expired": started and secs <= 0,
            "started": started,
        }

    return {
        "filed_at": _iso(filed),
        "demo_windows": demo,
        "card_member": {
            **block(cm_due, True),
            "window": cm_window,
            "starts_at": _iso(cm_from),
            "starts_on": cm_starts_on,
            "basis": "service policy",
            # Said plainly: this one is ours, and it is not pretending otherwise.
            "note": ("Frictionless service policy, not an American Express "
                     "regulation. Condition evidence decays quickly - packaging "
                     "is discarded and damaged goods are returned - so it is "
                     "collected while it still exists."),
        },
        "merchant": {
            **block(m_due, m_started),
            "window": m_window,
            "starts_at": _iso(m_from) if m_started else None,
            "starts_on": m_starts_on,
            "basis": mw["basis"],
            "citation": mw.get("citation"),
            "quote": mw.get("quote"),
            "section": mw.get("section"),
            "page": mw.get("page"),
            "source_id": mw.get("source_id"),
            "source_url": mw.get("source_url"),
            "note": mw.get("note"),
        },
    }
