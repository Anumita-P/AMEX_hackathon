"""Give every demo card member recent charges they have NOT yet disputed.

Why this exists
---------------
A dispute is raised against a charge on a statement, not typed from memory. The
filing screen therefore asks the card member to pick the charge - and if every
charge on the account is already disputed, there is nothing to pick and the
demo has to fall back to free-text intake.

Free-text intake mints a synthetic product with no listing image and no
reference description. That is not a cosmetic difference: image analysis has
nothing to compare the customer's photograph against, so `product_condition` -
the heaviest dimension in the decision at 0.30 - contributes almost nothing and
the case escalates for want of evidence that was never obtainable. Measured on
a self-filed damage claim: score -0.07, confidence 0.34, ESCALATE.

These charges point at products that DO carry reference data, so a dispute
filed against them can actually be assessed.

Idempotent: re-running replaces the same rows rather than adding more.
"""
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

DB = ROOT / "data" / "amex_disputes.db"

# (product, merchant, purchased-on). Products chosen because each has a listing
# image and a reference description in the seed data.
CATALOGUE = [
    ("P-3001", "M-2001", 75000.0, "2026-08-14T10:20:00Z"),   # Laptop Pro X
    ("P-3006", "M-2006", 21999.0, "2026-08-16T18:05:00Z"),   # SoundMax Pro ANC Headphones
    ("P-3008", "M-2008", 42000.0, "2026-08-11T09:40:00Z"),   # Oak Writing Desk
    ("P-9003", "M-2001",  6999.0, "2026-08-18T20:15:00Z"),   # StudioMax ANC Headphones
]

CARD_MEMBERS = [f"CM-100{i}" for i in range(1, 9)]


def seed(db_path: Path = DB) -> int:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    added = 0
    for cm in CARD_MEMBERS:
        if not conn.execute("SELECT 1 FROM card_members WHERE id=?", (cm,)).fetchone():
            continue
        for i, (pid, mid, price, ts) in enumerate(CATALOGUE):
            if not conn.execute("SELECT 1 FROM products WHERE id=?", (pid,)).fetchone():
                continue
            # Deterministic id, so re-running updates rather than duplicates.
            tid = f"T-BUY-{cm.split('-')[1]}-{i}"
            conn.execute(
                "INSERT OR REPLACE INTO transactions VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (tid, cm, mid, pid, price, "INR", ts,
                 f"AUTH-{cm[-4:]}{i}", "online", "known-device", "Delhi", 1))

            # A delivered online order has a delivery record. Without one the
            # `delivery_proof` dimension reads "no delivery record" and scores
            # against the customer for something that is not their doing - an
            # artefact of thin seed data, not a real evidential gap.
            delivered = ts.replace("T", "T").replace("Z", "Z")
            conn.execute(
                "INSERT OR REPLACE INTO shipments VALUES (?,?,?,?,?,?,?,?,?,?)",
                (f"SH-BUY-{cm.split('-')[1]}-{i}", tid, "BlueDart",
                 f"BD{cm[-4:]}{i}00", "DELIVERED", delivered, "Delhi", 1, 1, None))
            added += 1
    # Merchants in the demo set already carry policies; add one for any that
    # does not, so `return_policy` is a real fact rather than a blank.
    for mid in {c[1] for c in CATALOGUE}:
        if not conn.execute("SELECT 1 FROM policies WHERE merchant_id=?", (mid,)).fetchone():
            conn.execute("INSERT OR REPLACE INTO policies VALUES (?,?,?,?,?,?,?)",
                         (f"POL-BUY-{mid}", mid, "returns", "Returns & damage policy",
                          "Items damaged in transit may be returned within 14 days "
                          "of delivery for a full refund.", 1, 14))
    conn.commit()
    conn.close()
    return added


if __name__ == "__main__":
    n = seed()
    print(f"seeded {n} undisputed charges across {len(CARD_MEMBERS)} card members "
          f"-> {DB}")
