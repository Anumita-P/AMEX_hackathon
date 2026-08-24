#!/usr/bin/env python3
"""Build the prototype database from scratch.

  python scripts/build_db.py                 # curated cases only (fast)
  python scripts/build_db.py --synthetic N   # + N synthetic disputes (default 10000)

Ground truth is written to its own table and is NEVER read by the decision
engine (see tests/test_ground_truth_isolation.py).
"""
from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path

import _common  # noqa: F401
from app import config, db


def load_reference_data(conn) -> None:
    tax = config.taxonomy()
    for t in tax["types"]:
        conn.execute("INSERT OR REPLACE INTO internal_dispute_types (code, label, category) VALUES (?,?,?)",
                     (t["code"], t["label"], t["category"]))
    nm = config.network_mapping()
    for net, meta in nm["networks"].items():
        for rc in meta["reason_codes"]:
            conn.execute("INSERT OR REPLACE INTO network_reason_codes (network, code, label, description) "
                         "VALUES (?,?,?,?)", (net, rc["code"], rc["label"], rc["description"]))
    valid_codes = {t["code"] for t in tax["types"]}
    for net, rows in nm["mappings"].items():
        for row in rows:
            disc = None
            if row["internal"] not in valid_codes:
                disc = "mapping-only code (not in technical taxonomy)"
            conn.execute("INSERT INTO network_mappings (network, internal_code, reason_codes_json, note, discrepancy) "
                         "VALUES (?,?,?,?,?)",
                         (net, row["internal"], db.jdumps(row["reason_codes"]), row.get("note"), disc))
    # technical-only codes (in taxonomy, absent from supplied mapping)
    mapped = {r["internal"] for r in nm["mappings"]["AMEX"]}
    for code in valid_codes - mapped:
        conn.execute("INSERT INTO network_mappings (network, internal_code, reason_codes_json, note, discrepancy) "
                     "VALUES (?,?,?,?,?)", ("AMEX", code, "[]", None, "technical-only code (no supplied mapping)"))
    rules = config.evidence_rules()
    for type_code, items in rules["rules"].items():
        for it in items:
            conn.execute("INSERT INTO evidence_rules (type_code, item, kind, source, critical) VALUES (?,?,?,?,?)",
                         (type_code, it["item"], it["kind"], it["source"], int(it.get("critical", False))))
    conn.commit()


def load_curated(conn) -> int:
    src = config.DATA_DIR / "curated_cases.json"
    payload = json.loads(src.read_text(encoding="utf-8"))
    n = 0
    for c in payload["cases"]:
        did = f"D-{uuid.uuid4().hex[:8]}"
        cm, m, p, t = c["card_member"], c["merchant"], c["product"], c["transaction"]
        conn.execute("INSERT OR REPLACE INTO card_members VALUES (?,?,?,?,?)",
                     (cm["id"], cm["name"], cm["member_since"], cm["city"], cm["email_masked"]))
        conn.execute("INSERT OR REPLACE INTO merchants VALUES (?,?,?,?,?)",
                     (m["id"], m["name"], m["category"], m["dispute_rate"], m["response_rate"]))
        conn.execute("INSERT OR REPLACE INTO products VALUES (?,?,?,?,?,?,?)",
                     (p["id"], m["id"], p["name"], p["sku"], p["price_inr"],
                      p["listing_image"], p["reference_description"]))
        conn.execute("INSERT OR REPLACE INTO transactions VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                     (t["id"], cm["id"], m["id"], p["id"], t["amount_inr"], "INR", t["txn_ts"],
                      t["auth_code"], t["channel"], t["device"], t["location_city"], t["authenticated"]))
        if c.get("shipment"):
            s = c["shipment"]
            conn.execute("INSERT OR REPLACE INTO shipments VALUES (?,?,?,?,?,?,?,?,?,?)",
                         (s["id"], t["id"], s["carrier"], s["tracking_no"], s["status"], s["delivered_at"],
                          s["delivery_city"], s["gps_near_address"], s["signed"], s.get("delivery_photo")))
        if c.get("policy"):
            pol = c["policy"]
            conn.execute("INSERT OR REPLACE INTO policies VALUES (?,?,?,?,?,?,?)",
                         (pol["id"], m["id"], pol["kind"], pol["title"], pol["summary"],
                          pol["supports_claim"], pol["window_days"]))
        conn.execute(
            "INSERT INTO disputes (id, case_no, card_member_id, merchant_id, transaction_id, description, "
            "dropdown_selection, status, filed_at, network, amount_at_risk, curated, demo_key, ctx_json, "
            "integrity_ctx_json) VALUES (?,?,?,?,?,?,?,?,?,?,?,1,?,?,?)",
            (did, c["case_no"], cm["id"], m["id"], t["id"], c["description"], c["dropdown_selection"],
             c["status"], c["filed_at"], "AMEX", t["amount_inr"], c["demo_key"],
             db.jdumps(c["ctx"]), db.jdumps(c["integrity_ctx"])))
        for ev in c["evidence"]:
            conn.execute(
                "INSERT INTO evidence (id, dispute_id, item, kind, source, title, asset_path, data_json, "
                "verified, acquired_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (f"EV-{uuid.uuid4().hex[:10]}", did, ev["item"], ev["kind"], ev["source"], ev["title"],
                 ev.get("asset_path"), db.jdumps(ev.get("data", {})), ev.get("verified", 0), c["filed_at"]))
        gt = c["ground_truth"]
        conn.execute("INSERT INTO ground_truth VALUES (?,?,?,?)",
                     (did, gt["true_type"], gt["fair_outcome"], gt["notes"]))
        n += 1
    conn.commit()
    return n


def load_demo_extensions(conn) -> int:
    """Load the synthetic multi-party extension disputes (curated=0).

    These reuse the EXISTING card members / merchants inserted by
    :func:`load_curated` (same schema, same relationships) so several demo
    identities own more than one dispute. They carry no ground-truth rows and
    are decided at build time by the SAME engines (demo mode), so scores,
    explanations and audit history stay internally consistent.
    """
    src = config.DATA_DIR / "demo_extension_cases.json"
    if not src.exists():
        return 0
    from app.services.pipeline import run_pipeline_sync

    payload = json.loads(src.read_text(encoding="utf-8"))
    n = 0
    for c in payload["cases"]:
        did = c["id"]
        cm_id, m_id = c["card_member_id"], c["merchant_id"]
        p, t = c["product"], c["transaction"]
        conn.execute("INSERT OR REPLACE INTO products VALUES (?,?,?,?,?,?,?)",
                     (p["id"], m_id, p["name"], p["sku"], p["price_inr"],
                      p.get("listing_image"), p["reference_description"]))
        conn.execute("INSERT OR REPLACE INTO transactions VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                     (t["id"], cm_id, m_id, p["id"], t["amount_inr"], "INR", t["txn_ts"],
                      t["auth_code"], t["channel"], t["device"], t["location_city"], t["authenticated"]))
        if c.get("shipment"):
            s = c["shipment"]
            conn.execute("INSERT OR REPLACE INTO shipments VALUES (?,?,?,?,?,?,?,?,?,?)",
                         (s["id"], t["id"], s["carrier"], s["tracking_no"], s["status"], s["delivered_at"],
                          s["delivery_city"], s["gps_near_address"], s["signed"], s.get("delivery_photo")))
        conn.execute(
            "INSERT OR REPLACE INTO disputes (id, case_no, card_member_id, merchant_id, transaction_id, "
            "description, dropdown_selection, status, filed_at, network, amount_at_risk, curated, "
            "demo_key, ctx_json, integrity_ctx_json) VALUES (?,?,?,?,?,?,?,?,?,?,?,0,?,?,?)",
            (did, c["case_no"], cm_id, m_id, t["id"], c["description"], c["dropdown_selection"],
             c["status"], c["filed_at"], "AMEX", t["amount_inr"], c["demo_key"],
             db.jdumps(c["ctx"]), db.jdumps(c["integrity_ctx"])))
        for ev in c["evidence"]:
            conn.execute(
                "INSERT INTO evidence (id, dispute_id, item, kind, source, title, asset_path, data_json, "
                "verified, acquired_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (f"EV-{uuid.uuid4().hex[:10]}", did, ev["item"], ev["kind"], ev["source"], ev["title"],
                 ev.get("asset_path"), db.jdumps(ev.get("data", {})), ev.get("verified", 0), c["filed_at"]))
        conn.commit()
        # Decide with the real engines (demo mode at build time) so the extra
        # disputes show genuine outcomes in the portals.
        run_pipeline_sync(conn, did)
        n += 1
    conn.commit()
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", type=int, default=0, help="number of synthetic disputes to add")
    ap.add_argument("--db", type=str, default=None)
    args = ap.parse_args()

    if args.db:
        config.DB_PATH = Path(args.db)
    config.DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    if config.DB_PATH.exists():
        config.DB_PATH.unlink()
    db.init_db(str(config.DB_PATH))
    conn = db.connect(str(config.DB_PATH))
    load_reference_data(conn)
    n_curated = load_curated(conn)
    n_ext = load_demo_extensions(conn)
    print(f"reference data + {n_curated} curated demo cases + {n_ext} extension "
          f"disputes loaded -> {config.DB_PATH}")
    # Charges a card member can actually file against. Without these every
    # transaction on every demo account is already disputed, so the filing
    # screen has nothing to offer and falls back to reference-free intake.
    from seed_purchases import seed
    print(f"{seed(config.DB_PATH)} undisputed charges seeded for self-service filing")
    if args.synthetic > 0:
        from generate_synthetic import generate
        n_syn = generate(conn, args.synthetic)
        print(f"{n_syn} synthetic disputes generated (evaluation/analytics dataset)")
    conn.close()


if __name__ == "__main__":
    main()
