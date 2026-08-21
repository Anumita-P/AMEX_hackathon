"""SQLite persistence layer.

Prototype database: a single SQLite file keeps the demo fully offline.
Production architecture (PostgreSQL + Neo4j + Kafka) is described in
docs/ARCHITECTURE.md - the engine code is storage-agnostic by design.

SECURITY NOTE: the `ground_truth` table is written by the data generator and
read ONLY by the evaluation scripts. The decision engine never queries it
(verified by tests/test_ground_truth_isolation.py).
"""
from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone

from . import config

_local = threading.local()

SCHEMA = """
PRAGMA journal_mode=WAL;

CREATE TABLE IF NOT EXISTS card_members (
  id TEXT PRIMARY KEY, name TEXT, member_since TEXT, city TEXT, email_masked TEXT
);
CREATE TABLE IF NOT EXISTS merchants (
  id TEXT PRIMARY KEY, name TEXT, category TEXT, dispute_rate REAL, response_rate REAL
);
CREATE TABLE IF NOT EXISTS products (
  id TEXT PRIMARY KEY, merchant_id TEXT, name TEXT, sku TEXT, price_inr REAL,
  listing_image TEXT, reference_description TEXT
);
CREATE TABLE IF NOT EXISTS transactions (
  id TEXT PRIMARY KEY, card_member_id TEXT, merchant_id TEXT, product_id TEXT,
  amount_inr REAL, currency TEXT DEFAULT 'INR', txn_ts TEXT, auth_code TEXT,
  channel TEXT, device TEXT, location_city TEXT, authenticated INTEGER DEFAULT 1
);
CREATE TABLE IF NOT EXISTS shipments (
  id TEXT PRIMARY KEY, transaction_id TEXT, carrier TEXT, tracking_no TEXT,
  status TEXT, delivered_at TEXT, delivery_city TEXT, gps_near_address INTEGER,
  signed INTEGER, delivery_photo TEXT
);
CREATE TABLE IF NOT EXISTS policies (
  id TEXT PRIMARY KEY, merchant_id TEXT, kind TEXT, title TEXT, summary TEXT,
  supports_claim INTEGER, window_days INTEGER
);
CREATE TABLE IF NOT EXISTS disputes (
  id TEXT PRIMARY KEY, case_no TEXT, card_member_id TEXT, merchant_id TEXT,
  transaction_id TEXT, description TEXT, dropdown_selection TEXT, status TEXT,
  filed_at TEXT, internal_type TEXT, classification_confidence REAL,
  classification_model TEXT, network TEXT DEFAULT 'AMEX', reason_code TEXT,
  amount_at_risk REAL, integrity_score REAL, integrity_flag INTEGER DEFAULT 0,
  integrity_reasons TEXT, decision_score REAL, decision_action TEXT,
  decision_confidence REAL, explanation TEXT, explanation_facts TEXT,
  refund_amount REAL, burden TEXT, curated INTEGER DEFAULT 0, demo_key TEXT,
  ctx_json TEXT, integrity_ctx_json TEXT,
  resolution_minutes REAL, merchant_responded INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS evidence (
  id TEXT PRIMARY KEY, dispute_id TEXT, item TEXT, kind TEXT, source TEXT,
  title TEXT, asset_path TEXT, data_json TEXT, verified INTEGER DEFAULT 0,
  relevance REAL, reliability REAL, strength REAL, band TEXT,
  acquired_at TEXT, ai_analysis_json TEXT
);
CREATE TABLE IF NOT EXISTS merchant_responses (
  id TEXT PRIMARY KEY, dispute_id TEXT, statement TEXT, evidence_added_json TEXT,
  submitted_at TEXT
);
CREATE TABLE IF NOT EXISTS decisions (
  id TEXT PRIMARY KEY, dispute_id TEXT, created_at TEXT, score REAL,
  confidence REAL, action TEXT, explanation TEXT, refund_amount REAL, origin TEXT
);
CREATE TABLE IF NOT EXISTS analyst_actions (
  id TEXT PRIMARY KEY, dispute_id TEXT, analyst TEXT, action_taken TEXT,
  original_action TEXT, new_action TEXT, reason TEXT, created_at TEXT
);
CREATE TABLE IF NOT EXISTS feedback (
  id TEXT PRIMARY KEY, dispute_id TEXT, ai_action TEXT, analyst_action TEXT,
  agreement INTEGER, created_at TEXT
);
CREATE TABLE IF NOT EXISTS audit_events (
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, actor TEXT, action TEXT,
  entity_type TEXT, entity_id TEXT, before_json TEXT, after_json TEXT, reason TEXT
);
CREATE TABLE IF NOT EXISTS internal_dispute_types (
  code TEXT PRIMARY KEY, label TEXT, category TEXT
);
CREATE TABLE IF NOT EXISTS network_reason_codes (
  network TEXT, code TEXT, label TEXT, description TEXT,
  PRIMARY KEY (network, code)
);
CREATE TABLE IF NOT EXISTS network_mappings (
  network TEXT, internal_code TEXT, reason_codes_json TEXT, note TEXT,
  discrepancy TEXT
);
CREATE TABLE IF NOT EXISTS evidence_rules (
  type_code TEXT, item TEXT, kind TEXT, source TEXT, critical INTEGER
);
CREATE TABLE IF NOT EXISTS refunds (
  id TEXT PRIMARY KEY, dispute_id TEXT, amount_inr REAL, status TEXT, initiated_at TEXT
);
CREATE TABLE IF NOT EXISTS ground_truth (
  dispute_id TEXT PRIMARY KEY, true_type TEXT, fair_outcome TEXT, notes TEXT
);
CREATE INDEX IF NOT EXISTS idx_disputes_status ON disputes(status);
CREATE INDEX IF NOT EXISTS idx_evidence_dispute ON evidence(dispute_id);
CREATE INDEX IF NOT EXISTS idx_audit_entity ON audit_events(entity_type, entity_id);
-- Role-scoped lookups (merchant portal / card-member portal filtering)
CREATE INDEX IF NOT EXISTS idx_disputes_merchant ON disputes(merchant_id);
CREATE INDEX IF NOT EXISTS idx_disputes_card_member ON disputes(card_member_id);
"""


def connect(db_path: str | None = None) -> sqlite3.Connection:
    path = str(db_path or config.DB_PATH)
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def get_db() -> sqlite3.Connection:
    """One connection per thread."""
    if not hasattr(_local, "conn") or _local.conn is None:
        _local.conn = connect()
    return _local.conn


def init_db(db_path: str | None = None) -> None:
    conn = connect(db_path)
    conn.executescript(SCHEMA)
    conn.commit()
    conn.close()


def ensure_indexes(conn: sqlite3.Connection) -> None:
    """Idempotently create role-scoped indexes on databases built before they
    existed. Safe to call on every startup."""
    conn.execute("CREATE INDEX IF NOT EXISTS idx_disputes_merchant ON disputes(merchant_id)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_disputes_card_member ON disputes(card_member_id)")
    conn.commit()


def q(conn: sqlite3.Connection, sql: str, params: tuple = ()) -> list[dict]:
    return [dict(r) for r in conn.execute(sql, params).fetchall()]


def q1(conn: sqlite3.Connection, sql: str, params: tuple = ()) -> dict | None:
    rows = q(conn, sql, params)
    return rows[0] if rows else None


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def jdumps(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str)


def jloads(s):
    if s in (None, ""):
        return None
    try:
        return json.loads(s)
    except Exception:
        return None
