"""Compare the rulebook's requirements with the ones actually in force.

The problem
-----------
`configuration/evidence_rules.yaml` says a QD-01 dispute needs a QC record from
the merchant, and the only reason it says so is that a person typed it. Nobody
can check it, and if Amex changed the rule nothing in the system would notice.

The Merchant Regulations already publish this per reason code, under two
headings that map exactly onto the two parties:

    "Information provided with the Chargeback"           the card member's burden
    "Support required to request a Chargeback Reversal"  the merchant's burden

`scripts/derive_evidence_rules.py` extracts both. This module joins that
extraction to the live config and reports the difference, so a human can see -
for the first time - where the rulebook and the running system disagree.

Why a human still decides
-------------------------
Requirements decide whether a case can auto-resolve, so they must not shift
because a PDF parser behaved differently on a re-run. That is not hypothetical:
in the current extraction, C32 (goods damaged or defective - the primary demo
case) yields FOUR card-member requirements and ZERO merchant ones. The document
does specify them; the parser missed the section. Applied unreviewed, QD-01
would stop asking the merchant for anything, the merchant's burden would be
discharged by default, and every damage dispute would auto-approve. The suite
would stay green, because the tests check that config loads, not that it is
right.

So: derive, diff, and let someone tick the rows. `promote` writes only what was
ticked, and stamps each promoted item with the citation that justifies it.

Matching prose to items
-----------------------
The rulebook says "Proof that the Goods or Services were delivered to the
address specified by the Cardmember". The config says `delivery_confirmation`.
Deciding those are the same thing is a judgement about meaning, and the phrase
table that used to do this kind of work is exactly what mis-typed a QC record as
"unrecognised". So a model does it, over the ACTUAL item vocabulary read from
the config - it may only pick a name that already exists, or say the requirement
has no counterpart, in which case it proposes one and the reviewer sees that it
is new.
"""
from __future__ import annotations

import json
from pathlib import Path

import yaml

from .. import config
from ..ai import cache, gemini
from . import code_translation as ct

DERIVED_PATH = config.CONFIG_DIR / "evidence_rules_derived.yaml"
LIVE_PATH = config.CONFIG_DIR / "evidence_rules.yaml"

PARTY_KEYS = {"card_member": "card_member_must_provide",
              "merchant": "merchant_must_provide"}

SYSTEM = (
    "You align published card-network dispute requirements to an issuer's "
    "internal evidence vocabulary. You may only use item names from the list "
    "given to you. When a published requirement has no counterpart in that "
    "list, you say so and propose a name in the same snake_case style rather "
    "than forcing a poor match. Forcing a match is worse than reporting a gap: "
    "it silently satisfies a burden with the wrong document."
)

MATCH_SCHEMA = {
    "type": "object",
    "properties": {
        "alignments": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "requirement": {"type": "string",
                                    "description": "The published requirement, verbatim."},
                    "item": {"type": "string",
                             "description": "Existing item name, or the proposed new one."},
                    "is_new": {"type": "boolean",
                               "description": "True if `item` is not in the supplied vocabulary."},
                    "confidence": {"type": "number"},
                    "note": {"type": "string",
                             "description": "One short clause on why they correspond."},
                },
                "required": ["requirement", "item", "is_new", "confidence"],
            },
        }
    },
    "required": ["alignments"],
}


def load_derived() -> dict:
    if not DERIVED_PATH.exists():
        return {}
    try:
        return yaml.safe_load(DERIVED_PATH.read_text(encoding="utf-8")) or {}
    except Exception:
        return {}


def vocabulary() -> list[str]:
    """Every item name the live config already uses."""
    rules = config.evidence_rules()
    names = {e["item"] for e in rules.get("defaults", [])}
    for entries in rules.get("rules", {}).values():
        names.update(e["item"] for e in entries)
    return sorted(names)


def _align(requirements: list[str], party: str, title: str) -> list[dict]:
    """Map published prose to item names. Falls back to 'unmatched' when the
    model is unavailable, which is honest: nothing is silently matched."""
    reqs = [" ".join(str(r).split()) for r in requirements if str(r).strip()]
    if not reqs:
        return []
    vocab = vocabulary()
    prompt = (
        f"Reason code: {title}\n"
        f"These are the requirements the network places on the **{party.replace('_', ' ')}**:\n"
        + "\n".join(f"  {i + 1}. {r}" for i, r in enumerate(reqs))
        + "\n\nInternal evidence vocabulary (you may only choose from these):\n"
        + "\n".join(f"  - {v}" for v in vocab)
        + "\n\nFor each requirement, give the item that represents it. If none "
          "does, set is_new true and propose a snake_case name."
    )
    ck = cache.key_for("req_align", "", prompt, gemini.model_name("classification"))
    data = cache.get(ck)
    if data is None:
        out = gemini.generate(prompt, schema=MATCH_SCHEMA, system=SYSTEM,
                              stage="classification")
        if not out.ok:
            return [{"requirement": r, "item": None, "is_new": False,
                     "confidence": 0.0,
                     "note": f"could not be aligned: {out.error[:80]}"} for r in reqs]
        data = out.data
        cache.put(ck, data)
    known = set(vocab)
    aligned = []
    for a in data.get("alignments", []):
        item = (a.get("item") or "").strip() or None
        aligned.append({
            "requirement": a.get("requirement") or "",
            "item": item,
            "is_new": bool(a.get("is_new")) or (item is not None and item not in known),
            "confidence": round(float(a.get("confidence") or 0.0), 3),
            "note": (a.get("note") or "")[:200],
        })
    return aligned


def review(internal_types: list[str] | None = None) -> dict:
    """Rulebook vs live config, per internal dispute type.

    Pure read. Nothing here writes config.
    """
    derived = load_derived()
    if not derived:
        return {"available": False,
                "reason": "no derived matrix - run scripts/derive_evidence_rules.py",
                "types": []}

    live = config.evidence_rules()
    live_rules = live.get("rules", {})
    defaults = {e["item"] for e in live.get("defaults", [])}
    aliases = {}
    for family in live.get("item_alias_families", []) or []:
        for name in family:
            aliases.setdefault(name, set()).update(family)

    # AU code -> the derived entries that describe it (4553 has two).
    by_au: dict[str, list[dict]] = {}
    for entry in derived.get("reason_codes", []):
        au = ct.au_for(entry.get("reason_code", ""))
        if au:
            by_au.setdefault(au, []).append(entry)

    wanted = set(internal_types or [t["code"] for t in config.taxonomy()["types"]])
    out_types = []
    for t in config.taxonomy()["types"]:
        code = t["code"]
        if code not in wanted:
            continue
        au_codes = _au_codes_for(code)
        entries = [e for au in au_codes for e in by_au.get(au, [])]
        if not entries:
            continue

        current = {e["item"]: e for e in live_rules.get(code, [])}
        rows = []
        for entry in entries:
            for party, key in PARTY_KEYS.items():
                for a in _align(entry.get(key) or [], party,
                                f"{entry['reason_code']} {entry.get('title', '')}"):
                    item = a["item"]
                    have = item in current or item in defaults if item else False
                    if not have and item:
                        # an alias already in force satisfies it
                        have = bool(aliases.get(item, set()) & set(current) )
                    rows.append({
                        "item": item,
                        "party": party,
                        "requirement": a["requirement"],
                        "note": a["note"],
                        "confidence": a["confidence"],
                        "is_new_item": a["is_new"],
                        "status": ("unmatched" if not item else
                                   "already_required" if have else "would_add"),
                        "reason_code": entry["reason_code"],
                        "au_code": ct.au_for(entry["reason_code"]),
                        "reason_split": ct.reason_label(entry["reason_code"]),
                        "citation": entry.get("citation"),
                        "source_url": entry.get("source_url"),
                        "version_sha256": entry.get("version_sha256"),
                    })

        proposed_items = {r["item"] for r in rows if r["item"]}
        # In force but the rulebook never mentions it. NOT a deletion proposal -
        # the extraction is incomplete (C32 yields zero merchant requirements),
        # so absence here is far more likely to be a parser gap than a rule that
        # does not exist. Reported so a reviewer can look, never auto-removed.
        unmentioned = [{"item": i, "party": e.get("source") or "merchant",
                        "critical": bool(e.get("critical"))}
                       for i, e in current.items() if i not in proposed_items]

        out_types.append({
            "internal_type": code,
            "label": t.get("label"),
            "au_codes": au_codes,
            "reason_codes": sorted({e["reason_code"] for e in entries}),
            "rows": rows,
            "in_force_not_in_rulebook": unmentioned,
            "counts": {
                "would_add": sum(1 for r in rows if r["status"] == "would_add"),
                "already_required": sum(1 for r in rows if r["status"] == "already_required"),
                "unmatched": sum(1 for r in rows if r["status"] == "unmatched"),
            },
        })

    warnings = _extraction_warnings(derived)
    return {
        "available": True,
        "source": derived.get("source"),
        "source_url": derived.get("source_url"),
        "version_sha256": derived.get("version_sha256"),
        "status": derived.get("status"),
        "translation": ct.verify_against_derived(derived),
        "extraction_warnings": warnings,
        "types": out_types,
        "totals": {
            "types_reviewed": len(out_types),
            "would_add": sum(t["counts"]["would_add"] for t in out_types),
            "unmatched": sum(t["counts"]["unmatched"] for t in out_types),
        },
    }


def _au_codes_for(internal_type: str, network: str = "AMEX") -> list[str]:
    for row in config.network_mapping().get("mappings", {}).get(network, []):
        if row["internal"] == internal_type:
            return list(row.get("reason_codes") or [])
    return []


def _extraction_warnings(derived: dict) -> list[dict]:
    """Codes where one party's list came back empty.

    An empty side is almost always the parser losing a section, not the network
    asking for nothing, and it is the failure mode with teeth: an empty merchant
    list discharges the merchant's burden by default.
    """
    out = []
    for e in derived.get("reason_codes", []):
        for party, key in PARTY_KEYS.items():
            if not (e.get(key) or []):
                out.append({
                    "reason_code": e.get("reason_code"),
                    "au_code": ct.au_for(e.get("reason_code", "")),
                    "party": party,
                    "title": e.get("title"),
                    "detail": (f"the extraction produced no {party.replace('_', ' ')} "
                               f"requirements for {e.get('reason_code')}; the "
                               f"regulations do specify them, so this is a parser "
                               f"gap. Promoting nothing here is correct; "
                               f"promoting a REMOVAL would not be."),
                })
    return out


def promote(selections: list[dict], *, actor: str = "analyst",
            path: Path | None = None) -> dict:
    """Write accepted rows into evidence_rules.yaml, with their citation.

    `selections` is a list of {internal_type, item, party, critical?, kind?,
    citation?}. Only these rows are written; everything else is untouched.
    """
    target = path or LIVE_PATH
    raw = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    rules = raw.setdefault("rules", {})

    applied, skipped = [], []
    for sel in selections:
        code = (sel.get("internal_type") or "").strip()
        item = (sel.get("item") or "").strip()
        if not code or not item:
            skipped.append({**sel, "why": "missing internal_type or item"})
            continue
        entries = rules.setdefault(code, [])
        if any(e.get("item") == item for e in entries):
            skipped.append({**sel, "why": "already required"})
            continue
        entry = {
            "item": item,
            "kind": sel.get("kind") or "document",
            "source": sel.get("party") or "merchant",
            "critical": bool(sel.get("critical", False)),
        }
        # The point of the exercise: every promoted requirement can say why it
        # exists, in the words of the document that requires it.
        if sel.get("citation"):
            entry["derived_from"] = sel["citation"]
        if sel.get("requirement"):
            entry["description"] = " ".join(str(sel["requirement"]).split())[:300]
        if sel.get("version_sha256"):
            entry["source_sha256"] = sel["version_sha256"]
        entry["promoted_by"] = actor
        entries.append(entry)
        applied.append(entry | {"internal_type": code})

    if applied:
        header = ("# Evidence matrix. Entries carrying `derived_from` were promoted\n"
                  "# from the published regulations through the analyst review screen\n"
                  "# (see backend/app/rules/requirement_review.py); the rest were\n"
                  "# hand-written. Runtime always reads THIS file, never the\n"
                  "# derivation - a money decision must not move because a parser\n"
                  "# behaved differently on a re-run.\n")
        body = yaml.safe_dump(raw, sort_keys=False, allow_unicode=True, width=100)
        target.write_text(header + body, encoding="utf-8")
        config.reload_evidence_rules()

    return {"applied": applied, "skipped": skipped,
            "applied_count": len(applied), "skipped_count": len(skipped)}
