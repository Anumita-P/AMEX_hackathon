"""Translate between American Express's two reason-code schemes.

Why this is needed
------------------
Amex publishes the same rules under two code systems for different markets:

    AU   numeric        4553, 4554, 4521      <- what this deployment emits
    US   alphanumeric   C32,  C08,  A01       <- what the Merchant Regulations
                                                  International PDF prints

`configuration/network_mapping.yaml` was standardised on AU numeric. The
requirement matrix derived from the regulations
(`configuration/evidence_rules_derived.yaml`) is keyed by the US codes the
document itself uses. Without a translation the two cannot be joined at all -
a derived requirement for "C32" has no way to reach the disputes the running
system files under 4553.

The table below is the join, taken from REASON_CODE_CORRECTION_SPEC.md section 6.

One AU code, two US codes
-------------------------
4553 "Not As Described Or Defective Merchandise" carries two distinct reasons
in the AU guide, and the US scheme splits them into separate codes:

    C31  goods/services not as described   ->  4553 Reason 1
    C32  goods/services damaged/defective  ->  4553 Reason 2

So US -> AU is many-to-one and AU -> US is one-to-many. Requirements for 4553
are the union of both, which is correct: a card member disputing a damaged item
and one disputing a mis-described item are both filed under 4553 and the
merchant may be asked for either set.

Recomputing `internal_types`
----------------------------
The derived file carries an `internal_types` field, and it is NOT trusted here.
It was computed against the mapping as it stood before the reason-code audit, so
it says things like F10 (Missing Imprint, 4527) covers NR-01 and QD-05, and that
C08 covers only NR-02 and SP-04. Those were consequences of the old mapping's
errors. `internal_types_for` recomputes the join from the CORRECTED
network_mapping at call time, so the answer follows the config in force rather
than a snapshot of a config that was wrong.
"""
from __future__ import annotations

from .. import config

# US alphanumeric -> AU numeric. Source: REASON_CODE_CORRECTION_SPEC.md section 6,
# cross-checked against the `iso` field the derivation script reads off the
# regulations themselves (see `verify_against_derived`).
US_TO_AU: dict[str, str] = {
    # goods and services
    "C31": "4553",   # not as described            -> 4553 Reason 1
    "C32": "4553",   # damaged or defective        -> 4553 Reason 2
    "C08": "4554",   # not received / partial      -> 4554
    # billing and credit
    "C02": "4513",   # credit not processed        -> Credit Not Presented
    "C04": "4513",   # goods returned or refused   -> same AU code (Table 5-7)
    "C05": "4513",   # goods/services cancelled    -> same AU code (Table 5-8)
    "C14": "4515",   # paid by other means         -> Paid Through Other Means
    "C28": "4544",   # cancelled recurring billing -> Cancellation Of Recurring
    "P05": "4507",   # incorrect charge amount     -> Incorrect Transaction Amount
    "P22": "4507",   # non-matching card number    -> same AU code
    "P23": "4530",   # currency discrepancy        -> Currency Discrepancy
    "P08": "4512",   # duplicate charge            -> Multiple Processing
    "P01": "4523",   # unassigned card account     -> Unassigned Account Number
    "P03": "4752",   # credit presented as charge  -> Credit/Debit Presentment Error
    "P04": "4752",   # charge presented as credit  -> same AU code
    # fraud
    "F29": "4540",   # card not present            -> Card Not Present
    "F30": "4798",   # EMV counterfeit             -> Fraud Liability Shift
    "F31": "4763",   # EMV lost/stolen/non-received-> Fraud Full Recourse
    "F24": "4534",   # no cardmember authorisation -> Multiple ROCs
    "F10": "4527",   # missing imprint             -> Missing Imprint
    "F14": "4534",   # missing signature           -> Multiple ROCs
    # authorisation
    "A01": "4521",   # charge exceeds authorisation-> Invalid Authorisation
    "A02": "4755",   # no valid authorisation      -> No Valid Authorisation
    "A08": "4521",   # authorisation approval expired
    # process outcomes - emitted, never classified into
    "R03": "4517",   # insufficient reply          -> Support Illegible/Incomplete
    "R13": "4516",   # no reply                    -> Support Not Fulfilled
}

# The AU codes 4553 splits into, in the order the guide lists them.
AU_REASON_SPLIT: dict[str, dict[str, str]] = {
    "4553": {"C31": "Reason 1 - not as described",
             "C32": "Reason 2 - damaged or defective"},
}


def au_for(us_code: str) -> str | None:
    """AU numeric code for a US alphanumeric one, or None if unknown."""
    return US_TO_AU.get((us_code or "").strip().upper())


def us_for(au_code: str) -> list[str]:
    """Every US code that maps to this AU code. May be more than one."""
    au = (au_code or "").strip()
    return sorted(us for us, mapped in US_TO_AU.items() if mapped == au)


def reason_label(us_code: str) -> str | None:
    """Which numbered reason of a shared AU code this US code represents."""
    au = au_for(us_code)
    return AU_REASON_SPLIT.get(au or "", {}).get((us_code or "").upper())


def internal_types_for(au_code: str, network: str = "AMEX") -> list[str]:
    """Internal taxonomy types that file under this AU code, from live config.

    Recomputed from `network_mapping.yaml` every call rather than read from the
    derived file's stale `internal_types`.
    """
    out = []
    for row in config.network_mapping().get("mappings", {}).get(network, []):
        if au_code in (row.get("reason_codes") or []):
            out.append(row["internal"])
    return sorted(out)


def verify_against_derived(derived: dict) -> dict:
    """Check this table against the `iso` codes read off the regulations.

    The derivation script records the ISO/AU code printed beside each US code in
    the source document. That is an independent witness to the table above, so
    disagreement means one of the two is wrong and neither should be trusted
    silently. Returns a report; callers decide what to do with a mismatch.
    """
    agree, disagree, unknown = [], [], []
    for entry in derived.get("reason_codes", []):
        us = (entry.get("reason_code") or "").upper()
        printed = str(entry.get("iso") or "").strip()
        ours = US_TO_AU.get(us)
        if ours is None:
            unknown.append({"us_code": us, "iso_in_document": printed})
        elif printed and printed != ours:
            disagree.append({"us_code": us, "iso_in_document": printed,
                             "our_table": ours})
        else:
            agree.append(us)
    return {"agree": sorted(agree), "disagree": disagree, "unknown": unknown,
            "consistent": not disagree}
