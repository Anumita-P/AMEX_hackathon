"""Layers 2b-3: Evidence requirement mapping + dynamic collection.

Required evidence comes from configuration/evidence_rules.yaml (keyed by
internal type). Collection is simulated by adapters that query the unified
evidence repository (SQLite in the prototype). Missing items are tracked
explicitly - they drive 'REQUEST MORE EVIDENCE' outcomes.
"""
from __future__ import annotations

from .. import config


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

    available, missing = [], []
    for req in required:
        if req["item"] in repo_by_item:
            available.append({**req, "evidence": repo_by_item[req["item"]]})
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
