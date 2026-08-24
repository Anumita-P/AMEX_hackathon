#!/usr/bin/env python3
"""Do the configured dimension weights mean what they say?

A weight of 0.30 only carries 30% of the decision if the dimension it weights
can actually swing across the full -1..+1 signal range. If a dimension function
never returns anything outside -0.20..+0.20, its EFFECTIVE weight is a fifth of
its nominal one, and the config is describing a model that does not exist.

This enumerates the reachable signal range of every dimension by driving the
real decision engine over randomised evidence sets, then compares nominal
weight against achievable contribution.

    python scripts/audit_weights.py
"""
from __future__ import annotations

import itertools
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app import config                       # noqa: E402
from app.engines import decision, evidence_engine, scoring  # noqa: E402

random.seed(7)

# Evidence items worth exercising, by the category that uses them.
POOL = {
    "QD": ["customer_damage_photo", "customer_statement", "merchant_packaging_qc",
           "merchant_qc_record", "delivery_confirmation", "return_policy",
           "sku_record", "product_listing", "delivery_scan"],
    "NR": ["delivery_scan", "signature_proof", "gps_metadata", "delivery_photo",
           "shipping_record", "customer_statement", "merchant_response",
           "delivery_confirmation"],
    "BA": ["transaction_records", "original_transaction", "settlement_status",
           "refund_reference", "merchant_refund_confirmation", "customer_statement",
           "merchant_response"],
    "FR": ["authentication_status", "device_fingerprint", "transaction_location",
           "spending_history", "authorization_records", "customer_statement",
           "merchant_response"],
    "AR": ["authorization_records", "cancellation_record", "communication_history",
           "customer_statement", "merchant_response", "settlement_status"],
    "SP": ["booking_record", "checkin_record", "cancellation_record",
           "communication_history", "customer_statement", "merchant_response"],
}

AI_STATES = [
    None,
    {"verification": {"match": True, "similarity": 0.72, "instance_verified": None},
     "damage": {"damaged": True, "severity": "severe", "severity_score": 0.90, "confidence": 0.95,
                "product_consistent": True}},
    {"verification": {"match": True, "similarity": 0.55, "instance_verified": None},
     "damage": {"damaged": True, "severity": "minor", "severity_score": 0.25, "confidence": 0.6,
                "product_consistent": True}},
    {"verification": {"match": True, "similarity": 0.60, "instance_verified": None},
     "damage": {"damaged": False, "severity": "none", "severity_score": 0.0, "confidence": 0.8,
                "product_consistent": True}},
    {"verification": {"match": False, "similarity": 0.10, "instance_verified": None},
     "damage": {"damaged": None, "severity": "unknown", "severity_score": 0.0, "confidence": 0.3,
                "product_consistent": True}},
]

# Harvested from decision.py rather than guessed: these are exactly the keys the
# dimension functions read off an evidence row. An earlier version of this probe
# invented plausible-looking keys, every function that reads a real one returned
# its default, and the audit "found" a dozen dead dimensions that were only dead
# in the probe. Feed a function the fields it looks for, or you are measuring
# your own fixture.
DATA_KEYS = ["accounts_conflict", "atypical", "authenticated", "checked_in",
             "city_mismatch", "duplicate_detected", "mismatch",
             "near_registered_address", "single_order",
             "statement_matches_records", "strong", "supports_claim",
             "timely_filing", "two_authorizations_one_order", "unknown_device"]

CTX_KEYS = ["delivery_consistent", "partial_refund", "refund_confirmed_not_settled"]


def random_data() -> dict:
    """A row's data dict: a random subset of the real keys, randomly valued."""
    out = {}
    for k in random.sample(DATA_KEYS, random.randint(0, 5)):
        out[k] = random.choice([True, False])
    if random.random() < 0.3:
        out["ordered_sku"], out["shipped_sku"] = "SKU-A", random.choice(["SKU-A", "SKU-B"])
    if random.random() < 0.3:
        out["status"] = random.choice(["DELIVERED", "IN_TRANSIT", "SETTLED", "PENDING"])
    if random.random() < 0.3:
        out["delta_seconds"] = random.randint(2, 400)
    return out


def _row(item: str, ai=None, data=None, verified=True) -> dict:
    return {"id": f"EV-{item}", "item": item,
            "kind": "image" if "photo" in item or "listing" in item else "structured",
            "source": "card_member" if item.startswith("customer") else "merchant",
            "verified": int(verified), "ai": ai, "data": data or {},
            "critical": True}


def sample(category: str, trials: int = 2500) -> dict[str, list[float]]:
    items = POOL[category]
    seen: dict[str, list[float]] = {}
    ctx_claims = ["damage", "mismatch", "non_receipt", "duplicate", "fraud", "service"]
    for _ in range(trials):
        k = random.randint(0, len(items))
        chosen = random.sample(items, k)
        rows = []
        for it in chosen:
            ai = random.choice(AI_STATES) if ("photo" in it or "listing" in it) else None
            rows.append(_row(it, ai=ai, data=random_data(),
                             verified=random.random() > 0.25))
        scored = scoring.score_all(rows)
        ctx = {"claim": random.choice(ctx_claims), "amount_at_risk": 20000,
               "merchant_doc_items": ["merchant_packaging_qc"],
               "merchant_responded": random.random() > 0.5}
        for k in CTX_KEYS:
            if random.random() < 0.5:
                ctx[k] = random.choice([True, False])
        try:
            dims = decision._dimension_signals(category, decision._by_item(scored), ctx)
        except Exception:
            continue
        for name, (signal, _note) in dims.items():
            seen.setdefault(name, []).append(signal)
    return seen


def main() -> int:
    cfg = config.decision_config()
    weights = cfg["weights"]
    print("\nEffective vs nominal dimension weight")
    print("=" * 86)
    print(f"{'category / dimension':38} {'nominal':>8} {'signal range':>16} "
          f"{'reach':>7} {'effective':>10}")
    print("-" * 86)
    flagged = []
    for category, dims in weights.items():
        seen = sample(category)
        for name, w in dims.items():
            vals = seen.get(name, [])
            if not vals:
                print(f"  {category}/{name:32} {w:8.2f}   {'not reached':>14}")
                continue
            lo, hi = min(vals), max(vals)
            span = hi - lo
            reach = span / 2.0                     # 2.0 is the full -1..+1 span
            effective = w * reach
            mark = "  <-- " if reach < 0.5 else ""
            if reach < 0.5:
                flagged.append((category, name, w, lo, hi, effective))
            print(f"  {category}/{name:32} {w:8.2f}   {lo:+.2f} .. {hi:+.2f}   "
                  f"{reach:6.0%} {effective:10.3f}{mark}")
        print()

    print("=" * 86)
    if flagged:
        print(f"{len(flagged)} dimension(s) cannot reach half the signal range they are "
              f"weighted for:\n")
        for cat, name, w, lo, hi, eff in flagged:
            print(f"  {cat}/{name}: configured at {w:.2f}, but its signal only spans "
                  f"{lo:+.2f}..{hi:+.2f}, so it contributes at most {eff:.3f} — "
                  f"an effective weight of {eff:.0%}.")
    else:
        print("Every dimension can reach at least half its nominal range.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
