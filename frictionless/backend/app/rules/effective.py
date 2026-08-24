"""A dispute is decided under the rules that were in force when it was filed.

Why
---
Adding the CR family - six new dispute types the supplied workbook defines -
silently re-classified a curated case that had been resolving correctly for
months. `meera-refund-missing` moved from BA-04 to CR-01, CR-01 required a
document she was never going to hold, and she auto-denied at +0.445. The rule
change was correct; applying it backwards was not.

That is not a hypothetical hazard in a payments system, it is the ordinary
condition. Networks publish new reason codes and new evidence requirements
several times a year. A dispute filed in March and re-opened in September must
still be explainable under the March rulebook, or the explanation given to the
merchant at the time becomes a claim the system can no longer reproduce.

The rule index already works this way - it filters passages to the edition in
force on the transaction date. This extends the same discipline to the two
configs that decide outcomes: the taxonomy and the evidence matrix.

How
---
Any taxonomy type or evidence requirement may carry `effective_from: YYYY-MM-DD`.
Entries without one are treated as always in force, so every rule written before
this existed behaves exactly as it did. Resolution takes the dispute's filing
date and drops anything that had not commenced.

    types_as_of("2026-08-01")  ->  36 types, no CR family
    types_as_of("2026-09-01")  ->  42 types

What this deliberately does NOT do
----------------------------------
It does not pin *corrections*. When `4541` turned out not to exist, or the
merchant-documentation sign was found to be backwards, those were not rule
changes - they were the config being wrong about what the rules had always
said. Pinning those would preserve a mistake and call it provenance. Only
entries explicitly stamped `effective_from` are treated as commencing on a date;
a correction is simply applied.

The distinction is a judgement someone has to make each time, and it is the
right place for it: writing a date is a deliberate act, and its absence means
"this was always true".
"""
from __future__ import annotations

from datetime import date, datetime

from .. import config


def _as_date(value) -> date | None:
    """Parse a date, an ISO timestamp, or a `date`. None when unparseable."""
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value).strip().replace("Z", "+00:00")
    for parse in (lambda t: datetime.fromisoformat(t).date(),
                  lambda t: datetime.strptime(t[:10], "%Y-%m-%d").date()):
        try:
            return parse(text)
        except Exception:
            continue
    return None


def in_force(entry: dict, as_of=None) -> bool:
    """Had this entry commenced by `as_of`?

    An entry with no `effective_from` is always in force - which keeps every
    rule written before this mechanism existed behaving exactly as it did.
    """
    starts = _as_date(entry.get("effective_from"))
    if starts is None:
        return True
    when = _as_date(as_of)
    if when is None:
        return True          # no filing date to judge against: current rules
    return when >= starts


def types_as_of(as_of=None) -> list[dict]:
    """Taxonomy types in force on a date."""
    return [t for t in config.taxonomy()["types"] if in_force(t, as_of)]


def type_codes_as_of(as_of=None) -> list[str]:
    return [t["code"] for t in types_as_of(as_of)]


def requirements_as_of(internal_type: str, as_of=None) -> list[dict]:
    """Evidence requirements for a type, as they stood on a date.

    Filters both the always-required defaults and the per-type entries, so a
    requirement added to an existing type is also dated rather than retroactive.
    """
    rules = config.evidence_rules()
    items = [dict(r, critical=True) for r in rules.get("defaults", [])
             if in_force(r, as_of)]
    items += [dict(r) for r in rules.get("rules", {}).get(internal_type, [])
              if in_force(r, as_of)]
    return items


def ruleset_stamp(as_of=None) -> dict:
    """What was in force, for the audit trail.

    A decision has to be reproducible, which means recording not just the
    outcome but the ruleset that produced it.
    """
    codes = type_codes_as_of(as_of)
    return {
        "as_of": str(_as_date(as_of) or "current"),
        "taxonomy_version": config.taxonomy().get("version"),
        "evidence_rules_version": config.evidence_rules().get("version"),
        "network_mapping_version": config.network_mapping().get("version"),
        "types_in_force": len(codes),
        "families_in_force": sorted({c.split("-")[0] for c in codes}),
    }
