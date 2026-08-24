"""What a missed deadline means for the outcome.

The score answers "what does the evidence show?". It cannot answer "what should
happen when one side never answered?", because absence of evidence is not a
weak signal - it is a failure to discharge a burden, and burdens have a
direction. A case where the merchant ignored the request and a case where the
merchant proved their side both produce a middling score; they must not produce
the same outcome.

The rule, stated as the burden it implements
---------------------------------------------

    card member misses their window   -> AUTO_DENY
        The claim is theirs to make. Unsupported, it fails.

    merchant misses their window      -> AUTO_APPROVE
        Every category in `burden.py` puts the burden on the merchant to show
        the goods were as described, delivered, or authorised. Silence does not
        discharge it, and a merchant must not be able to keep a customer's money
        by not replying.

    both answered, evidence balanced  -> ESCALATE_TO_ANALYST
        Two documented sides and no clear direction is a judgement, not a
        collection problem. More paperwork will not fix it.

    still inside the window           -> REQUEST_MORE_EVIDENCE
        Nothing has failed yet. Name what is missing and keep asking.

"Missed" means *did not supply acceptable evidence*, not *sent nothing*. A file
that was read and rejected leaves its requirement outstanding, so a party who
uploads the wrong document repeatedly and runs out of time has missed the
window exactly as if they had stayed silent - and is told so each time, while
there is still time to correct it.

Why this sits outside `decision.run`
------------------------------------
`decision.run` weighs evidence and is deliberately ignorant of clocks. This
reads the clocks and nothing else. Keeping them apart means the scoring path
stays the same whether or not a deadline regime is configured, and the override
is a single, auditable, named step rather than a special case threaded through
the weighting.
"""
from __future__ import annotations

# Only these outcomes are reachable by timeout. An integrity flag still wins,
# and is applied after this, because a suspected fraud is never auto-resolved.
DENY = "AUTO_DENY"
APPROVE = "AUTO_APPROVE"
ESCALATE = "ESCALATE_TO_ANALYST"
REQUEST = "REQUEST_MORE_EVIDENCE"

# How close to zero counts as "no clear direction" when both sides answered.
# The decision config's own auto-resolve thresholds are the outer edges; inside
# this band the evidence points nowhere in particular.
NEUTRAL_BAND = 0.20


def _party(state: dict, name: str) -> dict:
    return (state.get("parties") or {}).get(name) or {}


def _failed(party: dict) -> bool:
    """Out of time, with something ESSENTIAL still owed.

    Not merely "something still owed". A party who produced everything the rules
    treat as blocking, and skipped an optional extra, has discharged their
    burden - and losing the dispute by default over an optional item is the kind
    of automation that has to be got right the first time. Measured: the curated
    `meera-refund-missing` was auto-denied at +0.445 because a non-critical
    courier receipt was outstanding, while every essential item was on file.
    """
    if not party.get("deadline", {}).get("expired"):
        return False
    critical = party.get("critical_outstanding")
    if critical is None:                      # older payload: fall back
        return not party.get("complete")
    return bool(critical)


def evaluate(state: dict, score: float, *, neutral_band: float = NEUTRAL_BAND) -> dict | None:
    """Return an outcome override, or None to leave the scored action alone.

    ``state`` is an ``intake.readiness`` result.
    """
    if not state:
        return None
    cm = _party(state, "card_member")
    merchant = _party(state, "merchant")

    cm_failed = _failed(cm)
    m_failed = _failed(merchant)

    def outstanding(party: dict) -> str:
        items = [o.get("label") or o.get("item") for o in party.get("outstanding") or []]
        return ", ".join(i for i in items if i) or "the evidence requested"

    # Both sides let the clock run out. Nobody discharged anything, so the
    # burden decides: it sits with the merchant, and they did not meet it.
    if cm_failed and m_failed:
        return {
            "action": APPROVE,
            "rule": "both_windows_expired",
            "reason": (
                "Neither party completed their evidence within the window. The "
                "burden of proof sits with the merchant, who did not discharge "
                f"it ({outstanding(merchant)} never arrived), so the dispute "
                "resolves in the card member's favour."),
        }

    if cm_failed:
        return {
            "action": DENY,
            "rule": "card_member_window_expired",
            "reason": (
                "The card member did not supply acceptable evidence within their "
                f"window ({outstanding(cm)} still outstanding). The claim is "
                "theirs to substantiate, so it cannot be upheld."),
        }

    if m_failed:
        return {
            "action": APPROVE,
            "rule": "merchant_window_expired",
            "reason": (
                "The merchant did not supply acceptable evidence within their "
                f"window ({outstanding(merchant)} still outstanding). The burden "
                "of proof is theirs and silence does not discharge it, so the "
                "dispute resolves in the card member's favour."),
        }

    both_complete = bool(cm.get("complete")) and bool(merchant.get("complete"))
    if both_complete and abs(score) < neutral_band:
        return {
            "action": ESCALATE,
            "rule": "both_complete_balanced",
            "reason": (
                f"Both parties supplied everything asked of them and the evidence "
                f"remains finely balanced (score {score:+.2f}). There is nothing "
                "further to request, so the case needs a human judgement."),
        }

    # Nothing has failed and nothing is deadlocked, so the scored action stands.
    #
    # There is deliberately no "still inside the window -> REQUEST_MORE_EVIDENCE"
    # branch here. That case is already handled where it belongs: the gate holds
    # the dispute in AWAITING_EVIDENCE, names every outstanding item, and sends
    # reminders until either the evidence arrives or the clock runs out. An
    # earlier version did override here and was wrong twice - it fired on demo
    # runs that resolve a case directly without passing the gate, turning a
    # legitimate AUTO_APPROVE (every item supplied, evidence one-sided) into a
    # request for evidence nobody was waiting for.
    return None
