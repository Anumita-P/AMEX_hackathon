"""Layer 7: Grounded, constrained reasoning (retrieval + NLG 'on a leash').

The decision engine emits structured facts; this module may ONLY rephrase those
facts into prose and attach rule citations. It cannot add, drop or alter a fact
- no free generation, no hallucination.

Citations are RETRIEVED, not looked up
--------------------------------------
Until now this module picked a rule id from a six-entry hard-coded dict and read
its text from `configuration/rules_kb.yaml`, eight sentences written by hand.
There was no query, no ranking and no source. It was nevertheless documented as
"RAG", including in the submitted technical design.

It now queries a real corpus fetched from primary sources (American Express
Merchant Regulations, the Merchant Operating Guide, the RBI Master Direction on
credit and debit cards) - see `configuration/rule_sources.yaml`. Retrieval is
hybrid BM25 + dense, filtered by jurisdiction, network and, critically, by the
TRANSACTION date: a dispute is cited against the rules in force when it
happened, not against whatever edition is current when the query runs.

The hand-written KB remains the fallback so the system still runs offline with
no corpus, and every citation carries whether it was retrieved or is the
synthetic stand-in.
"""
from __future__ import annotations

from .. import config

CATEGORY_RULE = {
    # Ids are the AU numeric reason codes the network mapping emits, so a
    # citation and a reason code are the same identifier (see rules_kb.yaml).
    "QD": {"damage": "AMEX-4553-R2", "mismatch": "AMEX-4553-R1",
           "default": "AMEX-4553-R2"},
    "NR": {"default": "AMEX-4554"},
    "BA": {"duplicate": "AMEX-4512", "refund": "AMEX-4513",
           "default": "AMEX-4512"},
    "FR": {"default": "AMEX-4540"},
    # Authorisation disputes are not fraud: they turn on whether a valid
    # authorisation existed, which is 4521, not the card-not-present code.
    "AR": {"default": "AMEX-4521"},
    # An unrendered service is non-receipt (4554 covers "goods and or
    # services"); a service delivered below the written standard is 4553 R1.
    "SP": {"below_standard": "AMEX-4553-R1", "default": "AMEX-4554"},
    # Cancellation / return / recurring. A subscription still billing after
    # cancellation is 4544; a return or cancellation owed a credit is 4513.
    "CR": {"recurring": "AMEX-4544", "default": "AMEX-4513"},
}

ACTION_PHRASE = {
    "AUTO_APPROVE": "Resolved in favour of the card member",
    "AUTO_DENY": "Resolved in favour of the merchant (claim denied)",
    "REPRESENT": "Resolved in favour of the merchant (representment supported)",
    "REQUEST_MORE_EVIDENCE": "More evidence is required before a decision",
    "ESCALATE_TO_ANALYST": "Escalated to a human analyst",
}


# Natural-language query per category+claim. These describe the SUBJECT of the
# dispute in the vocabulary the rulebooks themselves use, so lexical retrieval
# has the right anchor terms ("not as described", "credit not processed").
RETRIEVAL_QUERY = {
    ("QD", "damage"):   "goods or services damaged or defective on arrival, chargeback",
    ("QD", "mismatch"): "goods or services not as described, wrong item, differs from description",
    ("NR", "default"):  "goods or services not received or only partially received",
    ("BA", "duplicate"): "multiple processing, duplicate transaction charged twice",
    ("BA", "refund"):   "credit not processed, refund not applied to the account",
    ("FR", "default"):  "no cardmember authorisation, fraudulent transaction, unrecognised charge",
    ("AR", "default"):  "invalid authorisation, transaction amount exceeds the authorisation amount",
    ("SP", "default"):  "services not provided or not rendered as agreed, cancelled booking",
}


def _rules() -> dict:
    return {r["id"]: r for r in config.rules_kb()["rules"]}


def retrieve_rules(category: str, ctx: dict, k: int = 3) -> list[dict]:
    """Retrieve cited rule passages for this dispute, or [] if unavailable.

    ``ctx`` should carry ``txn_ts`` (the transaction timestamp), ``network`` and
    ``jurisdiction``. The transaction date - not today - selects which edition
    of the rules applies.
    """
    from ..rag.factory import get_rule_index

    index = get_rule_index()
    if index is None:
        return []
    claim = ctx.get("claim", "default")
    query = (RETRIEVAL_QUERY.get((category, claim))
             or RETRIEVAL_QUERY.get((category, "default"))
             or f"{category} dispute chargeback")
    as_of = (ctx.get("txn_ts") or "")[:10] or None
    try:
        hits = index.search(query, k=k, as_of=as_of,
                            jurisdiction=ctx.get("jurisdiction", "IN"),
                            network=ctx.get("network", "AMEX"))
    except Exception:
        return []
    return [{
        "citation": h["citation"],
        "publisher": h["publisher"],
        "section": h["section"],
        "page": h["page"],
        # A quote, never a paraphrase: legal wording is load-bearing and
        # "within two complete billing cycles" cannot be summarised safely.
        "quote": h["text"][:600].strip(),
        "score": h["score"],
        "source_id": h["source_id"],
        "source_url": h["canonical_url"],
        "version_sha256": h["sha256"],
        "effective_from": h["effective_from"],
        "as_of": as_of,
        "authority": h["authority"],
        "retrieval": h["retrieval"],
    } for h in hits]


def rule_citation(category: str, ctx: dict) -> dict:
    claim = ctx.get("claim", "default")
    rule_id = CATEGORY_RULE.get(category, {}).get(claim) or CATEGORY_RULE.get(category, {}).get("default", "AMEX-4553-R2")
    if ctx.get("refund_claim"):
        rule_id = "AMEX-4513"
    r = _rules().get(rule_id)
    return {"id": rule_id, "title": r["title"], "text": r["text"], "network": r["network"]} if r else {"id": rule_id}


def explain(decision: dict, classification: dict, integrity: dict,
            burden: dict, collection: dict, category: str, ctx: dict) -> dict:
    """Build the constrained explanation from structured facts only."""
    action = decision["action"]
    rule = rule_citation(category, ctx)
    citations = retrieve_rules(category, ctx)
    contribs = sorted(decision["contributions"].items(),
                      key=lambda kv: -abs(kv[1]["contribution"]))
    top = contribs[:3]

    parts = [f"{ACTION_PHRASE[action]} (score {decision['score']:+.2f}, "
             f"confidence {int(round(decision['confidence'] * 100))}%)."]

    for dim, c in top:
        if abs(c["contribution"]) < 0.005:
            continue
        direction = "supports the card member" if c["signal"] > 0 else \
            ("supports the merchant" if c["signal"] < 0 else "is neutral")
        parts.append(f"{dim.replace('_', ' ').title()} ({int(c['weight']*100)}% weight) {direction}: {c['note']}.")

    missing = collection.get("missing", [])
    if missing and action in ("REQUEST_MORE_EVIDENCE", "ESCALATE_TO_ANALYST"):
        names = ", ".join(m["item"].replace("_", " ") for m in missing)
        parts.append(f"Outstanding evidence: {names}.")

    if integrity.get("flag"):
        parts.append("Dispute Integrity raised an advisory flag; integrity signals never deny a claim, "
                     "they only route the case to human review.")
    if decision.get("requirements_exhausted"):
        parts.append(decision["requirements_exhausted"])
    if decision.get("integrity_override"):
        parts.append(decision["integrity_override"])

    parts.append(f"Burden of proof: {burden['bearer']} - {burden['obligation']} "
                 f"If not discharged: {burden['default_if_not_met']}")
    if citations:
        primary = citations[0]
        parts.append(f"Governing rule, retrieved from {primary['publisher']} - "
                     f"{primary['citation']} (as in force on "
                     f"{primary['as_of'] or 'the transaction date'}).")
    else:
        parts.append(f"Governing rule [{rule['id']}]: {rule['title']} "
                     f"(internal synthetic rule KB - no external corpus loaded).")

    facts = []
    for dim, c in contribs:
        facts.append({"dimension": dim, "weight": c["weight"], "signal": c["signal"],
                      "contribution": c["contribution"], "note": c["note"]})
    facts.append({"dimension": "burden_of_proof", "weight": None, "signal": None,
                  "contribution": None, "note": f"{burden['bearer']}: {burden['obligation']}"})
    if citations:
        facts.append({"dimension": "rule", "weight": None, "signal": None,
                      "contribution": None,
                      "note": f"{citations[0]['citation']} ({citations[0]['publisher']})"})
    else:
        facts.append({"dimension": "rule", "weight": None, "signal": None,
                      "contribution": None,
                      "note": f"[{rule['id']}] {rule['title']} (synthetic)"})
    if integrity.get("flag"):
        facts.append({"dimension": "integrity", "weight": None, "signal": None,
                      "contribution": None,
                      "note": "Advisory flag: " + "; ".join(integrity.get("reasons", []))})

    # plain-language 'why' list for the card member portal
    why = [c["note"] for _, c in top if abs(c["contribution"]) >= 0.005]

    from ..rag.factory import rag_info

    return {
        "text": " ".join(parts),
        "facts": facts,
        "rule_citation": rule,
        # Retrieved passages, quoted with provenance. Empty when no corpus is
        # loaded, in which case the synthetic KB above is what was used and the
        # explanation says so.
        "citations": citations,
        "retrieval": rag_info(),
        "why": why,
        "constrained": True,
        "generator": "Constrained NLG (template-grounded; no free LLM generation)",
    }
