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


def required_for(internal_type: str) -> list[dict]:
    rules = config.evidence_rules()
    items = [dict(r, critical=True) for r in rules.get("defaults", [])]
    for r in rules["rules"].get(internal_type, []):
        items.append(dict(r))
    return items


def collect(required: list[dict], repository: list[dict]) -> dict:
    """Match repository evidence against requirements.

    repository: rows from the evidence table (or synthetic dicts) each with
    at least an `item` key.
    """
    repo_by_item = {}
    for ev in repository:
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
            missing.append(req)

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
