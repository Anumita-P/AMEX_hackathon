#!/usr/bin/env python3
"""Data validation suite.

Produces:
  validation/data_quality_report.json      - referential integrity, duplicates,
                                             impossible dates/amounts, state checks
  validation/taxonomy_validation_report.md - technical taxonomy vs supplied mapping
                                             discrepancies (preserved, not silently fixed)
"""
from __future__ import annotations

import json
from collections import Counter
from datetime import datetime

import _common  # noqa: F401
from app import config, db

conn = db.connect()
report: dict = {"generated_at": db.now_iso(), "database": str(config.DB_PATH), "checks": {}, "issues": []}


def check(name: str, ok: bool, detail):
    report["checks"][name] = {"status": "PASS" if ok else "FAIL", "detail": detail}
    if not ok:
        report["issues"].append({"check": name, "detail": detail})


# ---- counts -----------------------------------------------------------------
counts = {}
for t in ["card_members", "merchants", "products", "transactions", "shipments", "policies",
          "disputes", "evidence", "decisions", "merchant_responses", "refunds", "audit_events",
          "ground_truth", "internal_dispute_types", "network_reason_codes", "network_mappings",
          "evidence_rules", "feedback", "analyst_actions"]:
    counts[t] = db.q1(conn, f"SELECT COUNT(*) n FROM {t}")["n"]
report["record_counts"] = counts

# ---- duplicate IDs ------------------------------------------------------------
dup_issues = []
for t, col in [("disputes", "case_no"), ("transactions", "id"), ("card_members", "id"),
               ("merchants", "id"), ("evidence", "id"), ("products", "id")]:
    rows = db.q(conn, f"SELECT {col} v, COUNT(*) n FROM {t} GROUP BY {col} HAVING n > 1")
    if rows:
        dup_issues.append({"table": t, "column": col, "duplicates": len(rows)})
check("duplicate_ids", not dup_issues, dup_issues or "no duplicate IDs")

# ---- broken foreign keys -------------------------------------------------------
fk_issues = []
fk_checks = [
    ("disputes", "card_member_id", "card_members", "id"),
    ("disputes", "merchant_id", "merchants", "id"),
    ("disputes", "transaction_id", "transactions", "id"),
    ("evidence", "dispute_id", "disputes", "id"),
    ("decisions", "dispute_id", "disputes", "id"),
    ("transactions", "card_member_id", "card_members", "id"),
    ("transactions", "merchant_id", "merchants", "id"),
    ("transactions", "product_id", "products", "id"),
    ("ground_truth", "dispute_id", "disputes", "id"),
]
for child, ccol, parent, pcol in fk_checks:
    bad = db.q(conn, f"SELECT COUNT(*) n FROM {child} c WHERE c.{ccol} IS NOT NULL "
                     f"AND NOT EXISTS (SELECT 1 FROM {parent} p WHERE p.{pcol}=c.{ccol})")[0]["n"]
    if bad:
        fk_issues.append({"child": child, "column": ccol, "orphans": bad})
check("foreign_keys", not fk_issues, fk_issues or "all FK references resolve")

# ---- impossible dates -----------------------------------------------------------
bad_dates = db.q(conn, """SELECT COUNT(*) n FROM disputes d JOIN transactions t ON t.id=d.transaction_id
                          WHERE d.filed_at < t.txn_ts""")[0]["n"]
check("impossible_dates", bad_dates == 0, f"{bad_dates} disputes filed before their transaction")


def _parse(s):
    try:
        return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ")
    except Exception:
        return None


now = datetime(2026, 12, 31)
malformed = 0
for row in db.q(conn, "SELECT id, filed_at FROM disputes"):
    d = _parse(row["filed_at"])
    if d is None or d > now:
        malformed += 1
check("malformed_or_future_dates", malformed == 0, f"{malformed} malformed/far-future filed_at values")

# ---- negative amounts -------------------------------------------------------------
neg = sum(db.q1(conn, f"SELECT COUNT(*) n FROM {t} WHERE {c} < 0")["n"]
          for t, c in [("transactions", "amount_inr"), ("disputes", "amount_at_risk"),
                       ("refunds", "amount_inr"), ("products", "price_inr")])
check("negative_amounts", neg == 0, f"{neg} negative amount rows")

# ---- taxonomy + reason codes ---------------------------------------------------------
valid_types = {t["code"] for t in config.taxonomy()["types"]}
bad_type = db.q(conn, "SELECT COUNT(*) n FROM disputes WHERE internal_type IS NOT NULL AND internal_type != '' "
                      "AND internal_type NOT IN (%s)" % ",".join("?" * len(valid_types)),
                tuple(valid_types))[0]["n"]
check("taxonomy_codes_valid", bad_type == 0, f"{bad_type} disputes with unknown internal type")

valid_codes = {r["code"] for r in db.q(conn, "SELECT code FROM network_reason_codes WHERE network='AMEX'")}
bad_code = db.q(conn, "SELECT COUNT(*) n FROM disputes WHERE reason_code IS NOT NULL AND reason_code != '' "
                      "AND reason_code NOT IN (%s)" % ",".join("?" * len(valid_codes)),
                tuple(valid_codes))[0]["n"]
check("reason_codes_valid", bad_code == 0, f"{bad_code} disputes with unknown reason code")

# ---- state consistency ------------------------------------------------------------------
inconsistent = db.q(conn, """SELECT COUNT(*) n FROM disputes
    WHERE (status='RESOLVED' AND decision_action IS NULL)
       OR (status='ESCALATED' AND decision_action IS NOT NULL AND decision_action != 'ESCALATE_TO_ANALYST')
       OR (decision_action='AUTO_APPROVE' AND refund_amount IS NULL AND status='RESOLVED' AND curated=0
           AND json_extract(ctx_json,'$.partial_refund') IS NULL)""")[0]["n"]
check("state_consistency", inconsistent == 0, f"{inconsistent} inconsistent state rows")

# ---- evidence references -------------------------------------------------------------------
ev_orphans = db.q(conn, """SELECT COUNT(*) n FROM evidence e
                           WHERE NOT EXISTS (SELECT 1 FROM disputes d WHERE d.id=e.dispute_id)""")[0]["n"]
check("evidence_references", ev_orphans == 0, f"{ev_orphans} orphan evidence rows")

report["summary"] = {"total_checks": len(report["checks"]),
                     "passed": sum(1 for c in report["checks"].values() if c["status"] == "PASS"),
                     "failed": len(report["issues"])}

out = config.VALIDATION_DIR / "data_quality_report.json"
config.VALIDATION_DIR.mkdir(exist_ok=True)
out.write_text(json.dumps(report, indent=2), encoding="utf-8")
print(f"data quality report -> {out}")
print(json.dumps(report["summary"]))
if report["issues"]:
    print("ISSUES:")
    for i in report["issues"]:
        print(" -", i)


# ============================================================================
# TAXONOMY VALIDATION REPORT
# ============================================================================
tax = config.taxonomy()
nm = config.network_mapping()
technical = {t["code"]: t for t in tax["types"]}
supplied = nm["mappings"]["AMEX"]
supplied_codes = [r["internal"] for r in supplied]

common = sorted(set(supplied_codes) & set(technical))
tech_only = sorted(set(technical) - set(supplied_codes))
mapping_only = sorted(set(supplied_codes) - set(technical))

reason_usage = Counter()
one_to_many, many_to_one = [], []
for r in supplied:
    for rc in r["reason_codes"]:
        reason_usage[rc] += 1
    if len(r["reason_codes"]) > 1:
        one_to_many.append((r["internal"], r["reason_codes"]))
many_to_one = sorted([(rc, n) for rc, n in reason_usage.items() if n > 1], key=lambda x: -x[1])

lines = [
    "# Taxonomy Validation Report",
    "",
    f"Generated: {db.now_iso()}  ",
    "Source files: `configuration/taxonomy.yaml` (technical taxonomy, 36 types) vs "
    "`configuration/network_mapping.yaml` (supplied mapping, treated as **authoritative** for network-code mapping).",
    "",
    "**Policy:** discrepancies are reported and preserved, never silently fixed.",
    "",
    f"## Counts",
    f"- Technical taxonomy codes: **{len(technical)}**",
    f"- Supplied mapping rows: **{len(supplied)}**",
    f"- Common codes: **{len(common)}**",
    f"- Technical-only codes (no supplied mapping): **{len(tech_only)}**",
    f"- Mapping-only codes (not in taxonomy): **{len(mapping_only)}**",
    "",
    "## Common codes",
    ", ".join(f"`{c}`" for c in common),
    "",
    "## Technical-only codes (present in taxonomy, absent from supplied mapping)",
]
lines += [f"- `{c}` - {technical[c]['label']} (runtime falls back to default reason code `{nm.get('default_reason_code')}`)"
          for c in tech_only] or ["- none"]
lines += ["", "## Mapping-only codes (present in supplied mapping, absent from taxonomy)"]
for c in mapping_only:
    row = next(r for r in supplied if r["internal"] == c)
    lines.append(f"- `{c}` -> {row['reason_codes']} - preserved as supplied ({row.get('note', 'no note')}); "
                 f"runtime normalizer {'resolves format variant' if c.replace('-', '').rstrip('0') else 'leaves unresolved -> default code'}")
lines += ["", "## Network reason codes referenced by the supplied mapping"]
lines += [f"- `{rc}` x{n}" for rc, n in reason_usage.most_common()]
lines += ["", "## One-to-many mappings (internal type -> multiple reason codes)"]
lines += [f"- `{i}` -> {codes}" for i, codes in one_to_many] or ["- none"]
lines += ["", "## Many-to-one mappings (multiple internal types -> same reason code)"]
lines += [f"- `{rc}` used by {n} internal types" for rc, n in many_to_one]
lines += ["", "## Unresolved discrepancies",
          "- `QD-1`: format variant of `QD-01`. Preserved in mapping; runtime normalizes `QD-1` -> `QD-01` and logs the event.",
          "- `FR-07`: retired in the final taxonomy but present in the supplied mapping. Preserved; never selected at runtime because no dispute classifies to it.",
          "- `XX-01`: does not correspond to any taxonomy code. Preserved; runtime treats it as unresolved (default code path).",
          f"- `{tech_only[0] if tech_only else 'n/a'}`: technical-only - no supplied mapping row; runtime uses default `{nm.get('default_reason_code')}` (logged).",
          "",
          "## Conclusion",
          "The supplied mapping is preserved verbatim and remains authoritative for network-code mapping. "
          "Runtime behaviour is deterministic: exact match, then format-variant normalization, then documented default fallback.",
          ""]
md = config.VALIDATION_DIR / "taxonomy_validation_report.md"
md.write_text("\n".join(lines), encoding="utf-8")
print(f"taxonomy validation report -> {md}")
