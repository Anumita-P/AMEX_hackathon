"""Audit trail - every material action is recorded.

Each entry: actor, action, entity, before, after, reason, UTC timestamp.
This is what makes the prototype feel (and behave) enterprise-grade.
"""
from __future__ import annotations

import uuid

from .. import db


def log(conn, actor: str, action: str, entity_type: str, entity_id: str,
        before=None, after=None, reason: str | None = None) -> str:
    aid = f"AUD-{uuid.uuid4().hex[:10]}"
    conn.execute(
        "INSERT INTO audit_events (ts, actor, action, entity_type, entity_id, before_json, after_json, reason) "
        "VALUES (?,?,?,?,?,?,?,?)",
        (db.now_iso(), actor, action, entity_type, entity_id,
         db.jdumps(before) if before is not None else None,
         db.jdumps(after) if after is not None else None, reason),
    )
    conn.commit()
    return aid


def trail(conn, entity_type: str, entity_id: str) -> list[dict]:
    return db.q(conn, "SELECT * FROM audit_events WHERE entity_type=? AND entity_id=? ORDER BY id",
                (entity_type, entity_id))
