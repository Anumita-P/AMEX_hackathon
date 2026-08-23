"""Burden of proof - surfaced for EVERY case (fairness safeguard #1).

Both parties see who must prove what, what discharges that burden, and which
way the outcome defaults if the burden is not met.
"""
from __future__ import annotations

BURDENS = {
    "QD": {
        "bearer": "Merchant",
        "obligation": "Show the item was undamaged / as described at the time of shipment.",
        "satisfies_with": ["Pre-shipment inspection or QC record", "Packaging evidence with condition check",
                            "Catalogue/SKU proof for description disputes"],
        "default_if_not_met": "Outcome leans toward the card member, weighted by verified evidence.",
        "rule": "AMEX-4553-R2",
    },
    "NR": {
        "bearer": "Merchant",
        "obligation": "Prove delivery to the address on file.",
        "satisfies_with": ["Carrier delivery scan", "Signature proof", "Geo-tagged delivery photograph"],
        "default_if_not_met": "Outcome defaults toward the card member (non-receipt upheld).",
        "rule": "AMEX-4554",
    },
    "BA": {
        "bearer": "Merchant / Network",
        "obligation": "Show the charge was correct, single and (for refund claims) that credit settled.",
        "satisfies_with": ["Order + authorization records", "Settlement proof or valid credit reference"],
        "default_if_not_met": "Duplicate or unproven amounts are credited to the card member.",
        "rule": "AMEX-4512",
    },
    "FR": {
        "bearer": "Shared (issuer investigates)",
        "obligation": "Card member affirms non-authorization; merchant must show authentication/authorization.",
        "satisfies_with": ["Authentication records (OTP/3DS)", "Device & location context", "Signed receipt"],
        "default_if_not_met": "Unauthenticated, unsupported charges lean toward the card member; behaviour alone never denies.",
        "rule": "AMEX-4540",
    },
    "AR": {
        "bearer": "Merchant",
        "obligation": "Show a valid authorization or an active agreement for the recurring charge.",
        "satisfies_with": ["Authorization record", "Consent/cancellation logs", "Agreement terms"],
        "default_if_not_met": "Outcome leans toward the card member.",
        "rule": "AMEX-4521",
    },
    "CR": {
        "bearer": "Merchant",
        "obligation": ("Show either that the cancellation or return never reached them, "
                       "or that the credit due was issued and settled."),
        "satisfies_with": ["Cancellation or return acknowledgement",
                           "Credit record with settlement reference",
                           "Terms the card member accepted at sign-up or renewal"],
        "default_if_not_met": ("A cancellation the merchant cannot rebut, with no credit "
                               "on file, resolves toward the card member."),
        "rule": "AMEX-4513",
    },
    "SP": {
        "bearer": "Merchant",
        "obligation": "Demonstrate the service was rendered as booked.",
        "satisfies_with": ["Check-in / usage / attendance records", "Service logs", "Signed acknowledgement"],
        "default_if_not_met": "Absent proof the claim defaults toward the card member unless evidence conflicts.",
        "rule": "AMEX-4554",
    },
}


def for_category(category: str) -> dict:
    b = BURDENS.get(category, BURDENS["BA"])
    return {**b, "category": category}
