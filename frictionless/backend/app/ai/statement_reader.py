"""Read what a party actually wrote, instead of scoring the fact that they wrote.

The problem
-----------
A written statement was scored on its item name and nothing else. Every merchant
response scored 0.74 and every card member statement 0.54, forever:

    merchant_response   0.60 base + 0.05 verified + 0.09 corroboration = 0.74
    customer_statement  0.40 base + 0.05 verified + 0.09 corroboration = 0.54

So a merchant who wrote a detailed rebuttal with dates and a QC reference, and a
merchant who wrote **"I wont provide any evidence"**, contributed exactly the
same weight to the decision. The engine had a language model available and was
not reading the one piece of evidence that is nothing but language.

What this does
--------------
Asks the model the questions a claims examiner would ask of a written account:

  * does it actually engage with THIS dispute, or is it off-topic boilerplate?
  * is it specific - dates, amounts, references, names - or bare assertion?
  * does it CONCEDE something? A merchant saying "we never inspected it" or
    refusing to answer is evidence, and evidence against themselves.
  * does it contradict the record, or the party's own other evidence?

The output is a multiplier on the item's base reliability, deliberately bounded.
A statement is still a statement: substance moves it within a range, it cannot
turn an assertion into proof.

What this is NOT
----------------
It does not decide anything, and it is not sentiment analysis. A furious,
badly-spelled account of a real cracked screen must score well; a calm, fluent
refusal to engage must not. The question is substance about this dispute, never
tone, literacy or politeness - and the prompt says so, because a model left to
its own devices will reward fluent writing, which would penalise exactly the
customers least able to argue for themselves.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

from . import cache, gemini

# How far reading the words may move the item's reliability. A statement that
# engages in detail is worth more than a bare assertion, but no statement is
# proof - so the ceiling stays below what a third-party record carries.
MAX_UPLIFT = float(os.environ.get("STATEMENT_MAX_UPLIFT", "0.18"))
MAX_PENALTY = float(os.environ.get("STATEMENT_MAX_PENALTY", "0.35"))

SYSTEM = (
    "You assess written statements submitted in payment-card disputes. You judge "
    "SUBSTANCE ONLY: whether the account engages with this particular dispute and "
    "how specific it is. You explicitly do NOT judge tone, spelling, grammar, "
    "politeness or fluency. A distressed, badly written account of a real problem "
    "is strong evidence; a calm, well-written refusal to engage is not. Judging "
    "writing quality would penalise the people least able to argue for themselves."
)

SCHEMA = {
    "type": "object",
    "properties": {
        "addresses_the_dispute": {
            "type": "boolean",
            "description": "Does it engage with THIS dispute at all?",
        },
        "specificity": {
            "type": "string",
            "enum": ["none", "low", "medium", "high"],
            "description": ("none = no factual content ('I won't provide evidence'). "
                            "high = dates, amounts, references, named steps taken."),
        },
        "concedes": {
            "type": "boolean",
            "description": ("Does the writer admit something that weakens their own "
                            "position - no inspection done, refusing to supply "
                            "evidence, acknowledging the other side's account?"),
        },
        "concession_detail": {"type": "string"},
        "contradicts_record": {
            "type": "boolean",
            "description": "Does it conflict with the transaction facts supplied?",
        },
        "refuses_to_engage": {
            "type": "boolean",
            "description": ("Is it a refusal to participate rather than an account "
                            "of events?"),
        },
        "substance": {
            "type": "number",
            "description": ("0-1. How much this statement actually contributes as "
                            "evidence about the dispute. 0 = contributes nothing."),
        },
        "summary": {"type": "string", "description": "One sentence for the analyst."},
    },
    "required": ["addresses_the_dispute", "specificity", "concedes",
                 "refuses_to_engage", "substance", "summary"],
}


@dataclass
class StatementReading:
    ok: bool
    addresses: bool = True
    specificity: str = "medium"
    concedes: bool = False
    concession_detail: str = ""
    contradicts: bool = False
    refuses: bool = False
    substance: float = 0.5
    summary: str = ""
    model: str = ""
    error: str = ""
    cached: bool = False

    @property
    def multiplier(self) -> float:
        """Scale factor on the item's base reliability.

        Anchored at 1.0 for an ordinary statement that engages with the dispute
        at moderate specificity, so the shipped behaviour is the midpoint rather
        than the ceiling - reading the words can move an item either way.
        """
        if self.refuses or not self.addresses:
            return 1.0 - MAX_PENALTY
        span = MAX_UPLIFT + MAX_PENALTY
        return round((1.0 - MAX_PENALTY) + span * max(0.0, min(1.0, self.substance)), 3)

    def public(self) -> dict:
        return {
            "read": True,
            "addresses_the_dispute": self.addresses,
            "specificity": self.specificity,
            "concedes": self.concedes,
            "concession_detail": self.concession_detail or None,
            "contradicts_record": self.contradicts,
            "refuses_to_engage": self.refuses,
            "substance": round(self.substance, 3),
            "multiplier": self.multiplier,
            "summary": self.summary,
            "model": self.model,
            "cached": self.cached,
        }


def available() -> bool:
    return gemini.available()


def read(text: str, *, party: str = "merchant", claim: str = "",
         context: dict | None = None) -> StatementReading:
    """Assess one written statement. Never raises; ok=False means fall back."""
    body = " ".join((text or "").split())
    if len(body) < 3:
        return StatementReading(False, error="empty statement")
    if not gemini.available():
        return StatementReading(False, error="GEMINI_API_KEY is not set")

    who = party.replace("_", " ")
    lines = [
        f"A {who} has written the following statement in a payment dispute.",
        "",
        f"THE DISPUTE: {claim.strip()[:600] or 'not supplied'}",
        "",
        f"THE {who.upper()}'S STATEMENT:",
        f"“{body[:3000]}”",
    ]
    known = {k: v for k, v in (context or {}).items() if v not in (None, "", [], {})}
    if known:
        lines += ["", "Transaction facts on file, for checking against:"]
        lines += [f"  - {k.replace('_', ' ')}: {v}" for k, v in known.items()]
    lines += [
        "",
        "Judge how much this contributes AS EVIDENCE about this dispute. A "
        "refusal to supply evidence, or an admission that no inspection was "
        "carried out, contributes nothing in the writer's favour - and is worth "
        "recording, because it is an admission. Remember: substance, never tone "
        "or writing quality.",
    ]
    prompt = "\n".join(lines)

    model = gemini.model_name("classification")
    ck = cache.key_for("statement", "", prompt, model)
    data = cache.get(ck)
    cached = data is not None
    if data is None:
        out = gemini.generate(prompt, schema=SCHEMA, system=SYSTEM,
                              stage="classification")
        if not out.ok:
            return StatementReading(False, error=out.error, model=out.model)
        data = out.data
        cache.put(ck, data)
        model = out.model

    return StatementReading(
        ok=True,
        addresses=bool(data.get("addresses_the_dispute", True)),
        specificity=(data.get("specificity") or "medium"),
        concedes=bool(data.get("concedes")),
        concession_detail=(data.get("concession_detail") or "").strip(),
        contradicts=bool(data.get("contradicts_record")),
        refuses=bool(data.get("refuses_to_engage")),
        substance=float(data.get("substance") or 0.0),
        summary=(data.get("summary") or "").strip(),
        model=model, cached=cached,
    )
