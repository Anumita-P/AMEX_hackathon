"""Layers 2b-3: Evidence requirement mapping + dynamic collection.

Required evidence comes from configuration/evidence_rules.yaml (keyed by
internal type). Collection is simulated by adapters that query the unified
evidence repository (SQLite in the prototype). Missing items are tracked
explicitly - they drive 'REQUEST MORE EVIDENCE' outcomes.
"""
from __future__ import annotations

from .. import config


def _alias_index() -> dict[str, set[str]]:
    """Map every item name to the full set of names that satisfy it.

    Built from ``item_alias_families`` in evidence_rules.yaml. An item with no
    family maps to just itself, so behaviour is unchanged for everything that
    is not explicitly grouped.
    """
    families = config.evidence_rules().get("item_alias_families", []) or []
    index: dict[str, set[str]] = {}
    for family in families:
        members = set(family)
        for name in family:
            index.setdefault(name, set()).update(members)
    return index


def role_index() -> dict[str, list[tuple[str, str]]]:
    """question -> [(item, strength)], strongest first.

    Built from ``item_roles`` in evidence_rules.yaml. Empty when the section is
    absent, so behaviour is unchanged for a config that has not declared roles.
    """
    roles = config.evidence_rules().get("item_roles", {}) or {}
    out: dict[str, list[tuple[str, str]]] = {}
    for question, tiers in roles.items():
        for tier in ("strong", "moderate", "weak"):
            for item in (tiers.get(tier) or []):
                out.setdefault(question, []).append((item, tier))
    return out


def roles_of(item: str) -> list[str]:
    """Which questions this item can help answer."""
    return [q for q, entries in role_index().items() if any(i == item for i, _ in entries)]


def answering(question: str, repository: list[dict]) -> list[dict]:
    """Evidence in `repository` that answers `question`, strongest first.

    Lets the decision engine ask what it actually wants to know - "what
    establishes item identity?" - instead of naming one item and missing an
    equivalent one filed under a different label.
    """
    ranked = role_index().get(question, [])
    order = {item: n for n, (item, _) in enumerate(ranked)}
    tier = dict(ranked)
    found = [dict(ev, role_strength=tier[ev["item"]]) for ev in repository
             if ev.get("item") in order]
    return sorted(found, key=lambda e: order[e["item"]])


def declared_kind(item: str) -> str | None:
    """The kind evidence_rules.yaml declares for an item, or None if unlisted.

    Lets the pipeline route an upload by what the item IS rather than by its file
    extension - a QC certificate photographed as a PNG is a document, not a
    photograph of the goods.
    """
    rules = config.evidence_rules()
    for entry in rules.get("defaults", []):
        if entry.get("item") == item:
            return entry.get("kind")
    for entries in rules.get("rules", {}).values():
        for entry in entries:
            if entry.get("item") == item:
                return entry.get("kind")
    return None


def required_for(internal_type: str, as_of=None) -> list[dict]:
    """What this dispute type requires, as the rules stood on `as_of`.

    `as_of` is the dispute's filing date. A requirement added after a dispute
    was filed is not applied to it - the case is decided under the rules that
    were in force when the customer raised it.
    """
    from ..rules import effective
    return effective.requirements_as_of(internal_type, as_of)


def required_for_dispute(dispute: dict) -> list[dict]:
    """What this dispute requires: the rules, plus anything since asked for.

    An analyst (or the pipeline, on a second pass) can name an item the rules
    for this type never listed - a chat transcript, a courier's proof-of-
    delivery photograph. Those have to become part of what the case is waiting
    on, or the ask is decorative: the portals would not list it, the gate would
    call the party complete without it, and the window would close on evidence
    nobody was tracking.

    Added items are never critical. A requirement invented after the fact must
    not be able to lose the case by default for the party who was asked - that
    power belongs to the rulebook, which is versioned and citable.
    """
    from ..services import clocks

    required = required_for(dispute.get("internal_type") or "",
                            as_of=dispute.get("filed_at"))
    have = {r.get("item") for r in required}
    for party in ("card_member", "merchant"):
        for item in clocks.outstanding_requests(dispute, party):
            if item in have:
                continue
            have.add(item)
            required.append({"item": item, "kind": "document", "source": party,
                             "critical": False, "origin": "requested"})
    # An item can be re-requested AFTER it was supplied - that is the ordinary
    # case where the first upload was unreadable. Carry the time of the latest
    # ask so `collect` can tell "you sent this" from "you sent this, and then
    # were asked for it again".
    # Spread the ask across the alias family. A merchant QC record is the same
    # evidence whether the rule calls it merchant_qc_record or
    # merchant_packaging_qc, so asking by one name must reopen the other.
    aliases = _alias_index()
    latest: dict[str, str] = {}
    for rnd in clocks.rounds(dispute):
        for item in rnd.get("items") or []:
            for name in aliases.get(item, {item}):
                if rnd.get("at", "") > latest.get(name, ""):
                    latest[name] = rnd["at"]
    for req in required:
        when = latest.get(req["item"])
        if when:
            req["requested_at"] = when
    return required


def rejection(row: dict) -> dict | None:
    """Why this evidence row does not count, or None if it does.

    The document engine already decides whether a file is the thing it was filed
    as, and records the verdict on the row. Nothing read it here, so a file that
    had been thrown out still satisfied its requirement by NAME: the gate
    reported "evidence complete on both sides" while the decision engine, which
    does read the verdict, scored the same case as "merchant documentation 1/2
    provided" and asked for more evidence. The two halves disagreed and the
    party holding the case was told only that something more was needed.
    """
    analysis = row.get("ai_analysis")
    if not isinstance(analysis, dict):
        return None

    item = row.get("item") or ""
    doc = analysis.get("document")
    if isinstance(doc, dict):
        bad = doc.get("misfiled") or doc.get("contradicted")
        if isinstance(bad, dict):
            # "wrong_document" is a decision about a slot, not a fact about the
            # page, so it is re-evaluated here from the type the reader stored
            # rather than trusted as frozen. A merchant uploaded a real delivery
            # confirmation, the reader typed it correctly, and it stayed
            # rejected after the rule that rejected it had been corrected -
            # because the verdict, not the reading, was what had been saved.
            #
            # The reading is expensive and is kept. The decision is cheap and is
            # made fresh, so correcting a requirement takes effect on evidence
            # already on file instead of only on the next upload.
            # Only re-decidable when the reader stored what it read. Without a
            # doc_type there is nothing to re-evaluate against, so the recorded
            # verdict is all there is and it stands.
            if bad.get("problem") != "wrong_document" or not doc.get("doc_type"):
                return bad
            from . import document_engine
            live = document_engine.misfiling(
                item, doc.get("doc_type"), True,
                char_count=doc.get("char_count") or 1)
            if live:
                return {**live, "reads_as": doc.get("doc_type"),
                        "read_by": bad.get("read_by")}
        elif doc.get("doc_type"):
            # Equally, a requirement tightened after the fact must be able to
            # turn away a file that was accepted under the looser rule.
            from . import document_engine
            live = document_engine.misfiling(
                item, doc.get("doc_type"), True,
                char_count=doc.get("char_count") or 1)
            if live:
                return {**live, "reads_as": doc.get("doc_type")}

    return _image_rejection(analysis, item)


# Items whose job is to evidence the CONDITION of the disputed goods. Only these
# may be rejected for failing to show that condition.
#
# This list is the fix for a regression: applying the condition test to every
# image rejected the merchant's `merchant_packaging_photo` because "the laptop
# is shown with the lid closed, so the screen condition cannot be verified" -
# which is true, and irrelevant. A packaging photograph evidences packaging. A
# product listing evidences what was advertised. Neither is a damage photo, and
# judging them by whether they show damage marks valid evidence as junk.
CONDITION_EVIDENCE_ITEMS = {
    "customer_damage_photo", "customer_photo",
}


def _image_rejection(analysis: dict, item: str = "") -> dict | None:
    """A photograph that cannot answer the question it was filed to answer.

    Documents had this and photographs did not, so an image every reader agreed
    was useless still satisfied its requirement. Measured on a real case: a card
    member uploaded a printed label as their damage photograph. The relevance
    gate typed it "label" at 0.998, Stage B refused to assess it, and the vision
    model independently returned usable=false - and the gate still recorded the
    card member as complete, because something had been uploaded under the right
    item name. The case escalated instead of asking for a usable photograph.

    Rejecting it puts the requirement back on the outstanding list, which is
    what makes the rest work: while the window is open the card member is told
    the photo is unusable and asked for another, and if the window closes with
    it still unusable the deadline rule denies - the claim was never
    substantiated. That is the same treatment a mis-filed document already got.

    Only unambiguous verdicts count. "Cannot tell" is not "unusable": a
    photograph the models cannot interpret is weak evidence, and weak evidence
    is the scoring engine's business, not the gate's.
    """
    # WHEN THE MISMATCH IS THE CLAIM, IT IS THE PROOF.
    #
    # A card member disputing "I received the wrong item" evidences it with a
    # photograph of the wrong item. Rejecting that photo for showing a different
    # product than the one ordered rejects the evidence for proving the case.
    # Measured on the curated `sara-wrong-product`: ground truth CARD_MEMBER,
    # score +0.768, and it auto-denied because both of her photographs were
    # thrown out as "wrong_product".
    mismatch_is_the_claim = (analysis.get("claim") or "") == "mismatch"

    if item not in CONDITION_EVIDENCE_ITEMS:
        # Still worth rejecting a photograph of the WRONG PRODUCT whatever slot
        # it was filed in - that is about identity, not about condition - unless
        # the wrong product is precisely what is being alleged.
        stage_a = (analysis.get("vlm") or {}).get("stage_a") or {}
        if stage_a.get("identity_match") == "mismatch" and not mismatch_is_the_claim:
            return _wrong_product(analysis, stage_a)
        return None

    # The relevance gate ruled it out before Stage B ever ran.
    if analysis.get("evidence_actionable") is False:
        rel = analysis.get("relevance") or {}
        kind = rel.get("predicted")
        return {
            "problem": "unusable_photograph",
            "detail": ("this photograph does not show the item's condition"
                       + (f" - it reads as a {kind}" if kind else "")
                       + ", so it cannot support the claim. Please upload a "
                         "photograph of the item itself showing the damage."),
            "read_by": "relevance gate"
                       + (f" ({rel.get('confidence'):.0%} confident)"
                          if isinstance(rel.get("confidence"), (int, float)) else ""),
        }

    vlm = analysis.get("vlm") or {}
    stage_a, stage_b = vlm.get("stage_a") or {}, vlm.get("stage_b") or {}

    # The vision model says the condition cannot be judged from this image.
    if stage_b.get("usable_as_condition_evidence") is False:
        return {
            "problem": "unusable_photograph",
            "detail": (stage_b.get("description")
                       or "the item's condition cannot be judged from this image")
                      + ". Please upload a photograph of the item itself.",
            "read_by": vlm.get("model") or "vision model",
        }

    # It shows a different product than the one that was bought. Not weak
    # evidence about this dispute - evidence about something else. Unless the
    # dispute IS that a different product arrived, in which case it is the case.
    if stage_a.get("identity_match") == "mismatch" and not mismatch_is_the_claim:
        return _wrong_product(analysis, stage_a)
    return None


def _wrong_product(analysis: dict, stage_a: dict) -> dict:
    return {
        "problem": "wrong_product",
        "detail": (stage_a.get("reason")
                   or "the item shown is not the product on this transaction")
                  + ". Please upload a photograph of the item you purchased.",
        "read_by": (analysis.get("vlm") or {}).get("model") or "vision model",
    }


def collect(required: list[dict], repository: list[dict]) -> dict:
    """Match repository evidence against requirements.

    repository: rows from the evidence table (or synthetic dicts) each with
    at least an `item` key.

    An item is satisfied only by evidence that was actually ACCEPTED. A rejected
    file leaves its requirement outstanding and carries the reason with it, so
    the party who sent it is told what was wrong and what to send instead.
    """
    repo_by_item, rejected_by_item = {}, {}
    for ev in repository:
        why = rejection(ev)
        if why:
            rejected_by_item.setdefault(ev["item"], []).append({**why, "row": ev})
        else:
            repo_by_item.setdefault(ev["item"], []).append(ev)

    aliases = _alias_index()
    available, missing = [], []
    for req in required:
        names = aliases.get(req["item"], {req["item"]})
        matched = [n for n in names if n in repo_by_item]
        # Asked for again after the last accepted upload? Then it is owed
        # again. Without this an analyst asking for a clearer copy of a
        # document the party had already sent showed the party nothing
        # outstanding, so the one thing they were meant to do was the one
        # thing the portal never listed.
        asked_at = req.get("requested_at")
        if matched and asked_at:
            newest = max((row.get("acquired_at") or "")
                         for n in matched for row in repo_by_item[n])
            if newest < asked_at:
                matched = []
        if matched:
            rows = [row for n in matched for row in repo_by_item[n]]
            entry = {**req, "evidence": rows}
            # Record the substitution explicitly. An alias must never be a
            # silent swap: the analyst and the audit trail see what actually
            # satisfied the requirement.
            substitutes = [n for n in matched if n != req["item"]]
            if substitutes:
                entry["satisfied_by"] = substitutes
                entry["alias_note"] = (
                    f"required '{req['item']}' satisfied by "
                    f"{', '.join(sorted(substitutes))} (same evidence family)")
            available.append(entry)
        else:
            # Distinguish "you never sent this" from "you sent something and it
            # was not accepted". They need different sentences: the second one
            # has to say what arrived, what was wrong with it, and what to send.
            turned_away = [r for n in names for r in rejected_by_item.get(n, [])]
            # Newest first. A party who has uploaded three times needs to be
            # told what was wrong with the LAST one - showing the first
            # rejection means they are still reading about a file they have
            # already replaced.
            turned_away.sort(key=lambda r: (r.get("row") or {}).get("acquired_at") or "",
                             reverse=True)
            entry = dict(req)
            if turned_away:
                first = turned_away[0]
                entry["rejected"] = {
                    "count": len(turned_away),
                    "problem": first.get("problem"),
                    "detail": first.get("detail"),
                    "reads_as": first.get("reads_as"),
                    "read_by": first.get("read_by"),
                }
            missing.append(entry)

    # annotate each requirement with the question it exists to answer, so the
    # explanation can say WHY an item was needed rather than only that it was
    for group in (available, missing):
        for entry in group:
            r = roles_of(entry["item"])
            if r:
                entry["answers"] = r

    total = len(required)
    n_avail = len(available)
    crit_total = sum(1 for r in required if r.get("critical"))
    crit_avail = sum(1 for a in available if a.get("critical"))
    all_ratio = (n_avail / total) if total else 0.0
    crit_ratio = (crit_avail / crit_total) if crit_total else 1.0
    return {
        "required": required,
        "available": available,
        "missing": missing,
        "completeness": round(all_ratio, 3),
        "completeness_display": round(all_ratio * 100),
        "critical_completeness": round(crit_ratio, 3),
        "weighted_completeness": round(0.6 * crit_ratio + 0.4 * all_ratio, 3),
        "required_count": total,
        "available_count": n_avail,
        "missing_count": len(missing),
        "missing_critical": [m["item"] for m in missing if m.get("critical")],
    }
