"""How RAG plugs into reasoning.py WITHOUT letting any model invent facts.

The pattern is:

    Decision engine (facts)   --->  Templates (fixed wording)
                                          +
    RuleRetriever (citations) --->  attached per factor
                                          |
                                          v
                    Explanation = templates + citations ONLY

Three properties this preserves, and why each matters:

  * The PRIMARY governing rule is still chosen deterministically by
    `reasoning.rule_citation()` from configuration. Retrieval only ever adds
    *supporting* references beside it. If the index disagreed with the config,
    the config wins - an embedding must not be able to change which rule
    governs a dispute.
  * No text is generated. Retrieval fetches stored rule text; the templates
    state the facts; citations bind the two. Nothing is paraphrased by a model.
  * Retrieval is optional. With no index, `attach_citations` returns the
    explanation untouched and flags `retrieval.available = False`. The
    decision, the score and the deterministic citation are unchanged.

A local LLM could be added here to REPHRASE the assembled statements for
fluency under a constrained prompt that forbids adding or dropping facts, with
post-generation verification that every rule_id and number survives verbatim.
That step would be cosmetic; the citation-bearing explanation below is already
complete and auditable, so it is deliberately not implemented.
"""
from __future__ import annotations

from .retriever import get_retriever


def _facts_from_contributions(contribs: list[tuple[str, dict]]) -> list[str]:
    """Turn the decision engine's factor breakdown into a retrieval query."""
    facts = []
    for dim, c in contribs:
        note = (c.get("note") or "").strip()
        if note:
            facts.append(f"{dim.replace('_', ' ')}: {note}")
    return facts


def retrieve_supporting_rules(type_code: str, category: str, network: str,
                              contribs: list[tuple[str, dict]],
                              primary_rule_id: str | None = None,
                              k: int = 3) -> dict:
    """Fetch supporting rules for these facts, excluding the primary citation.

    Returns a provenance dict that is safe to embed in the API response whether
    or not retrieval is available.
    """
    retriever = get_retriever()
    if not retriever.ready:
        return {"available": False, "reason": retriever.reason, "rules": []}

    facts = _facts_from_contributions(contribs)
    # Over-fetch by one so removing the primary rule still leaves k results.
    hits = retriever.retrieve(type_code, category, network, facts, k=k + 1)
    rules = [r for r in hits if r["rule_id"] != primary_rule_id][:k]
    return {
        "available": True,
        "reason": None,
        "rules": rules,
        "n_documents": len(retriever.meta),
        "embed_model": "sentence-transformers/all-MiniLM-L6-v2",
        "filter": "network + dispute-type eligibility applied before dense rerank",
    }


def attach_citations(facts: list[dict], rules: list[dict]) -> list[dict]:
    """Bind one retrieved citation to each of the top weighted factors.

    Only factors that carry an actual weighted contribution are cited; burden,
    rule and integrity rows are descriptive and are left alone. Each rule is
    used at most once, so a citation never implies more support than exists.
    """
    if not rules:
        return facts
    queue = list(rules)
    out = []
    for f in facts:
        f = dict(f)
        if queue and f.get("contribution") is not None and abs(f["contribution"]) >= 0.005:
            r = queue.pop(0)
            f["citation"] = {"rule_id": r["rule_id"], "title": r["title"],
                             "similarity": r["similarity"]}
        out.append(f)
    return out


def citation_sentence(rules: list[dict]) -> str:
    """One sentence naming the supporting rules, for the prose explanation."""
    if not rules:
        return ""
    refs = ", ".join(f"[{r['rule_id']}] {r['title']}" for r in rules)
    return f"Supporting rules retrieved for these facts: {refs}."
