"""Layer 7: Grounded, constrained reasoning (RAG + NLG 'on a leash').

The decision engine emits structured facts; this module may ONLY rephrase
those facts into prose and attach rule citations retrieved from the rule KB.
It cannot add, drop or alter any fact - no free generation, no hallucination.
"""
from __future__ import annotations

from .. import config

CATEGORY_RULE = {
    "QD": {"damage": "AMEX-C32", "mismatch": "AMEX-C33", "default": "AMEX-C32"},
    "NR": {"default": "AMEX-D11"},
    "BA": {"duplicate": "AMEX-D24", "refund": "AMEX-C08", "default": "AMEX-D24"},
    "FR": {"default": "AMEX-F10"},
    "AR": {"default": "AMEX-F10"},
    "SP": {"default": "AMEX-S21"},
}

ACTION_PHRASE = {
    "AUTO_APPROVE": "Resolved in favour of the card member",
    "AUTO_DENY": "Resolved in favour of the merchant (claim denied)",
    "REPRESENT": "Resolved in favour of the merchant (representment supported)",
    "REQUEST_MORE_EVIDENCE": "More evidence is required before a decision",
    "ESCALATE_TO_ANALYST": "Escalated to a human analyst",
}


def _rules() -> dict:
    return {r["id"]: r for r in config.rules_kb()["rules"]}


def rule_citation(category: str, ctx: dict) -> dict:
    claim = ctx.get("claim", "default")
    rule_id = CATEGORY_RULE.get(category, {}).get(claim) or CATEGORY_RULE.get(category, {}).get("default", "AMEX-C32")
    if ctx.get("refund_claim"):
        rule_id = "AMEX-C08"
    r = _rules().get(rule_id)
    return {"id": rule_id, "title": r["title"], "text": r["text"], "network": r["network"]} if r else {"id": rule_id}


def explain(decision: dict, classification: dict, integrity: dict,
            burden: dict, collection: dict, category: str, ctx: dict) -> dict:
    """Build the constrained explanation from structured facts only."""
    action = decision["action"]
    rule = rule_citation(category, ctx)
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
    if decision.get("integrity_override"):
        parts.append(decision["integrity_override"])

    parts.append(f"Burden of proof: {burden['bearer']} - {burden['obligation']} "
                 f"If not discharged: {burden['default_if_not_met']}")
    parts.append(f"Governing rule [{rule['id']}]: {rule['title']}.")

    facts = []
    for dim, c in contribs:
        facts.append({"dimension": dim, "weight": c["weight"], "signal": c["signal"],
                      "contribution": c["contribution"], "note": c["note"]})
    facts.append({"dimension": "burden_of_proof", "weight": None, "signal": None,
                  "contribution": None, "note": f"{burden['bearer']}: {burden['obligation']}"})
    facts.append({"dimension": "rule", "weight": None, "signal": None,
                  "contribution": None, "note": f"[{rule['id']}] {rule['title']}"})
    if integrity.get("flag"):
        facts.append({"dimension": "integrity", "weight": None, "signal": None,
                      "contribution": None,
                      "note": "Advisory flag: " + "; ".join(integrity.get("reasons", []))})

    # plain-language 'why' list for the card member portal
    why = [c["note"] for _, c in top if abs(c["contribution"]) >= 0.005]

    return {
        "text": " ".join(parts),
        "facts": facts,
        "rule_citation": rule,
        "why": why,
        "constrained": True,
        "generator": "Constrained NLG (template-grounded; no free LLM generation)",
    }
