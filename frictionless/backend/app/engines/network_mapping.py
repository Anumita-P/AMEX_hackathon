"""Layer 2a: Internal Dispute Type -> Network Reason Code.

The supplied mapping file is authoritative. It contains known discrepancies
(format variants, retired codes) which are preserved and documented in
validation/taxonomy_validation_report.md. This module normalizes format
variants (e.g. 'QD-1' -> 'QD-01') and logs anything unresolved.
"""
from __future__ import annotations

import re

from .. import config

_EVENTS: list[dict] = []


def mapping_table(network: str = "AMEX") -> list[dict]:
    return [m for m in config.network_mapping()["mappings"].get(network, [])]


def _normalize_code(code: str, valid: set[str]) -> tuple[str | None, str | None]:
    """Return (resolved_code_or_None, note_or_None)."""
    if code in valid:
        return code, None
    m = re.match(r"^([A-Z]{2})-(\d{1,2})$", code or "")
    if m:
        padded = f"{m.group(1)}-{int(m.group(2)):02d}"
        if padded in valid:
            return padded, f"format variant normalized: {code} -> {padded}"
    return None, f"unresolved mapping code: {code}"


def resolve(internal_code: str, network: str = "AMEX", context: dict | None = None) -> dict:
    tax_codes = {t["code"] for t in config.taxonomy()["types"]}
    nm = config.network_mapping()
    default_code = nm.get("default_reason_code", "4555")
    notes: list[str] = []

    selected_row = None
    for row in mapping_table(network):
        resolved, note = _normalize_code(row["internal"], tax_codes)
        if note:
            notes.append(note)
        if resolved == internal_code:
            selected_row = row
            break

    if selected_row is None:
        notes.append(f"no mapping for {internal_code}; using default {default_code}")
        codes, selector = [default_code], None
    else:
        codes, selector = list(selected_row["reason_codes"]), selected_row.get("selector")

    # one-to-many selection: pick using context when a selector exists
    code = codes[0]
    if len(codes) > 1 and selector == "full_liability_if_confirmed_fraud":
        code = codes[1] if (context or {}).get("confirmed_fraud") else codes[0]

    reason_meta = next((r for r in nm["networks"][network]["reason_codes"] if r["code"] == code), None)
    return {
        "network": network,
        "internal_code": internal_code,
        "reason_code": code,
        "reason_label": reason_meta["label"] if reason_meta else "Unknown",
        "all_candidate_codes": codes,
        "selector": selector,
        "supplied_mapping_notes": notes,
        "default_reason_code": default_code,
    }
