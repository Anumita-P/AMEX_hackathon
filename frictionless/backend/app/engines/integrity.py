"""Layer 5: Dispute Integrity Engine - ADVISORY ONLY.

Completely separate from evidence quality. Detects behavioural signals:
unusual dispute frequency, unusual transaction timing, merchant dispute rate,
repeated customer-merchant dispute relationship, device/location anomalies.

Hard guarantees (enforced in decision.py and in tests):
  * Integrity NEVER produces a DENY.
  * A raised flag can only force human review (ESCALATE), or nothing.
"""
from __future__ import annotations

from .. import config

WEIGHTS = {
    "prior_disputes": 0.28,
    "merchant_dispute_rate": 0.18,
    "unusual_timing": 0.17,
    "device_location_anomaly": 0.22,
    "repeat_relationship": 0.15,
}


def _signal_prior(n: int) -> float:
    return min(1.0, n / 3.0)


def _signal_merchant_rate(rate_pct: float) -> float:
    return min(1.0, max(0.0, rate_pct) / 10.0)


def run(context: dict) -> dict:
    """context keys: prior_disputes_90d, merchant_dispute_rate_pct,
    txn_hour, device_known, location_matches, prior_cm_merchant_disputes."""
    signals = {
        "prior_disputes": _signal_prior(int(context.get("prior_disputes_90d", 0))),
        "merchant_dispute_rate": _signal_merchant_rate(float(context.get("merchant_dispute_rate_pct", 0.0))),
        "unusual_timing": 1.0 if int(context.get("txn_hour", 12)) in (0, 1, 2, 3, 4) else 0.0,
        "device_location_anomaly": 1.0 if (not context.get("device_known", True)
                                            or not context.get("location_matches", True)) else 0.0,
        "repeat_relationship": min(1.0, int(context.get("prior_cm_merchant_disputes", 0)) / 2.0),
    }
    weighted = sum(WEIGHTS[k] * v for k, v in signals.items())
    suspicion = round(0.05 + 0.95 * weighted, 2)

    reasons = []
    if signals["prior_disputes"] > 0:
        reasons.append(f"{context.get('prior_disputes_90d')} prior dispute(s) in the last 90 days")
    if signals["merchant_dispute_rate"] >= 0.3:
        reasons.append(f"merchant dispute rate {context.get('merchant_dispute_rate_pct')}%")
    if signals["unusual_timing"]:
        reasons.append("transaction at an unusual hour (00:00-05:00)")
    if signals["device_location_anomaly"]:
        reasons.append("unknown device and/or location mismatch vs. card member profile")
    if signals["repeat_relationship"] > 0:
        reasons.append("repeated disputes between this card member and merchant")

    threshold = config.decision_config()["integrity"]["suspicion_review_threshold"]
    flag = suspicion >= threshold
    return {
        "suspicion_score": suspicion,
        "flag": flag,
        "review_threshold": threshold,
        "signals": {k: round(v, 2) for k, v in signals.items()},
        "reasons": reasons,
        "advisory_only": True,
        "policy": "Integrity can force human review. It can NEVER directly produce a DENY.",
    }
