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

import re
from datetime import datetime, timedelta, timezone

# The card member's window. A product policy, deliberately uncited.
CARD_MEMBER_HOURS = 24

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


def for_dispute(dispute: dict, ctx: dict | None = None) -> dict:
    """Both parties' evidence deadlines for one dispute.

    Deadlines run from the moment the dispute was filed, because that is when
    both parties were told what was needed.
    """
    ctx = ctx or {}
    filed = _parse(dispute.get("filed_at"))
    now = datetime.now(timezone.utc)

    mw = merchant_window(ctx)
    cm_due = filed + timedelta(hours=CARD_MEMBER_HOURS)
    m_due = filed + timedelta(days=mw["days"])

    def block(due: datetime) -> dict:
        remaining = due - now
        secs = int(remaining.total_seconds())
        return {
            "due": _iso(due),
            "due_date": due.strftime("%Y-%m-%d"),
            "seconds_left": secs,
            "hours_left": round(secs / 3600, 1),
            "days_left": max(0, (due.date() - now.date()).days),
            "expired": secs <= 0,
        }

    return {
        "filed_at": _iso(filed),
        "card_member": {
            **block(cm_due),
            "window": f"{CARD_MEMBER_HOURS} hours",
            "basis": "service policy",
            # Said plainly: this one is ours, and it is not pretending otherwise.
            "note": ("Frictionless service policy, not an American Express "
                     "regulation. Condition evidence decays quickly - packaging "
                     "is discarded and damaged goods are returned - so it is "
                     "collected while it still exists."),
        },
        "merchant": {
            **block(m_due),
            "window": f"{mw['days']} days",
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
