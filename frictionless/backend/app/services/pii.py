"""PII handling & presentation.

Policy (product-level):
  * Cardholder NAME is readable to an authorized viewer (a merchant needs to
    identify the customer when investigating a dispute) - NOT asterisk-masked.
  * Card number (PAN) is ALWAYS masked to its last four (``•••• 4821``); the full
    PAN is never exposed. We surface a deterministic synthetic last-four derived
    from the member id (the prototype stores no real PAN).
  * Email / phone / address are not exposed to merchants (data minimization).

We describe protected documents as "Protected / Access controlled" in the UI; we
only claim "encrypted" where encryption is actually implemented (uploads).
"""
from __future__ import annotations

import hashlib

from .access import Actor


def card_last4(card_member_id: str | None) -> str:
    """Deterministic synthetic card last-four (no real PAN stored)."""
    if not card_member_id:
        return "0000"
    digest = hashlib.sha256(card_member_id.encode()).hexdigest()
    return str(int(digest[:8], 16) % 10000).zfill(4)


def masked_card(card_member_id: str | None) -> str:
    return "•••• " + card_last4(card_member_id)


def mask_name(name: str | None) -> str | None:
    """Asterisk-mask a name (used for CSV exports / unauthenticated contexts)."""
    if not name:
        return name
    return " ".join(
        (p[0] + "•" * max(1, len(p) - 1)) if p else p for p in name.split()
    )


def mask_email(email: str | None) -> str | None:
    if not email or "@" not in email:
        return email
    local, _, dom = email.partition("@")
    if not local:
        return email
    return (local[0] + "***") + "@" + dom


def mask_phone(phone: str | None) -> str | None:
    if not phone:
        return phone
    digits = "".join(ch for ch in str(phone) if ch.isdigit())
    if len(digits) < 4:
        return "******"
    return "******" + digits[-4:]


def project_card_member(cm: dict | None, actor: Actor) -> dict | None:
    """Shape the card_member object for the viewer.

    - analyst: full record (name readable; email stored masked upstream) + last4.
    - merchant: name READABLE (needed to investigate), email + city removed,
      masked card last4 added.
    - card_member: their own record, readable, masked last4 added.
    """
    if not cm:
        return cm
    cm = dict(cm)
    cm["card_last4"] = card_last4(cm.get("id"))
    if actor.is_merchant:
        cm.pop("email_masked", None)     # merchants don't need the email
        cm.pop("city", None)             # address detail not needed
    return cm


def project_list_row(row: dict, actor: Actor) -> dict:
    """List rows: cardholder name stays readable; add masked card last4."""
    row = dict(row)
    row["card_last4"] = card_last4(row.get("card_member_id"))
    return row
