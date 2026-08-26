"""Analyse evidence that has not been analysed yet.

The pipeline reads every file once, on its first pass. Anything that arrives
afterwards - a replacement document, a second photograph, a merchant's written
response - was stored, re-scored, and never read.

The consequence, measured on a live case: six product listings uploaded after
the first pass, every one of them the wrong file, every one scoring 0.55
MODERATE. A merchant response consisting of random letters scoring 0.74. Not
because a model judged them generously, but because no model ever saw them:
`score_item` finds no reading on the row and falls back to the flat reliability
of the item's NAME, which is where this project started and exactly what it set
out to stop doing.

So this module exists to be called before any re-score. It reads only what has
not been read - the content-addressed cache makes a second look on unchanged
bytes nearly free anyway, but skipping the work keeps the hosted-model quota
for files that need it.
"""
from __future__ import annotations

from .. import db

STATEMENT_ITEMS = ("customer_statement", "merchant_response")


def _needs(analysis: dict | None, key: str) -> bool:
    return not isinstance(analysis, dict) or key not in analysis


def analyse_pending(conn, dispute: dict, rows: list[dict]) -> int:
    """Read any evidence row carrying no reading yet. Returns how many were read.

    Rows are mutated in place (``r["ai"]``) so the caller can score immediately
    without re-reading the database.
    """
    from ..engines import document_engine, vision_engine
    from .pipeline import is_image_evidence, open_image_evidence

    case_id = dispute["id"]
    ctx = db.jloads(dispute.get("ctx_json")) or {}
    txn = ctx.get("transaction") or {}
    product = ctx.get("product") or {}
    shipment = ctx.get("shipment") or {}
    reference = product.get("listing_image") if product else None
    read = 0

    # ---- written accounts ------------------------------------------------
    try:
        from ..ai import statement_reader
        if statement_reader.available():
            claim = dispute.get("description") or ""
            context = {k: dispute.get(k) for k in ("amount_at_risk", "merchant_name")}
            for r in rows:
                if r.get("item") not in STATEMENT_ITEMS:
                    continue
                if not _needs(r.get("ai"), "statement"):
                    continue
                text = ((r.get("data") or {}).get("statement") or "").strip()
                if len(text) < 3:
                    continue
                try:
                    reading = statement_reader.read(
                        text, party=(r.get("source") or "merchant"),
                        claim=claim, context=context)
                except Exception:
                    continue
                if not reading.ok:
                    continue
                _store(conn, r, "statement", reading.public())
                read += 1
    except Exception:
        pass

    # ---- photographs ------------------------------------------------------
    for r in rows:
        if r.get("item") in STATEMENT_ITEMS or not is_image_evidence(r):
            continue
        # The listing is the Stage A reference, never damage-scored; it is read
        # as a document below so that a file dropped there is still checked.
        if r.get("item") == "product_listing":
            continue
        if not _needs(r.get("ai"), "damage"):
            continue
        try:
            with open_image_evidence(r) as path:
                if not path:
                    continue
                ai = vision_engine.analyse_image(
                    path, reference,
                    (product.get("reference_description") or "") if product else "",
                    (product.get("name") or "product") if product else "product",
                    claim=dispute.get("description") or None)
        except Exception:
            continue
        _store_many(conn, r, ai)
        read += 1

    # ---- documents --------------------------------------------------------
    for r in rows:
        if r.get("item") in STATEMENT_ITEMS:
            continue
        if r.get("kind") not in ("document", "upload"):
            continue
        if is_image_evidence(r) and r.get("item") != "product_listing":
            continue
        if not _needs(r.get("ai"), "document"):
            continue
        try:
            da = document_engine.analyse(r, txn, product, shipment)
        except Exception:
            continue
        if not da.get("available"):
            continue
        r["doc"] = da
        _store(conn, r, "document", da)
        read += 1

    if read:
        conn.commit()
        from . import audit
        audit.log(conn, "system", "evidence_read_on_recalculation", "dispute",
                  case_id, after={"rows_read": read},
                  reason="evidence that arrived after the first pass had never "
                         "been analysed, and was scoring on its item name alone")
    return read


def _store(conn, row: dict, key: str, value) -> None:
    existing = db.jloads(row.get("ai_analysis_json")) or {}
    existing[key] = value
    row["ai"] = existing
    row["ai_analysis_json"] = db.jdumps(existing)
    conn.execute("UPDATE evidence SET ai_analysis_json=? WHERE id=?",
                 (row["ai_analysis_json"], row["id"]))


def _store_many(conn, row: dict, blocks: dict) -> None:
    existing = db.jloads(row.get("ai_analysis_json")) or {}
    existing.update(blocks)
    row["ai"] = existing
    row["ai_analysis_json"] = db.jdumps(existing)
    conn.execute("UPDATE evidence SET ai_analysis_json=? WHERE id=?",
                 (row["ai_analysis_json"], row["id"]))
