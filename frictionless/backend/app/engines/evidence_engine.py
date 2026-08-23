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


def required_for(internal_type: str) -> list[dict]:
    rules = config.evidence_rules()
    items = [dict(r, critical=True) for r in rules.get("defaults", [])]
    for r in rules["rules"].get(internal_type, []):
        items.append(dict(r))
    return items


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
    doc = analysis.get("document")
    if not isinstance(doc, dict):
        return None
    bad = doc.get("misfiled") or doc.get("contradicted")
    return bad if isinstance(bad, dict) else None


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
