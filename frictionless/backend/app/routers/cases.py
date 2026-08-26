import uuid

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from .. import db
from ..services import access, store
from ..services.access import Actor, resolve_actor

router = APIRouter(tags=["cases"])


def _conn():
    return db.get_db()


class DisputeIntake(BaseModel):
    description: str
    dropdown_selection: str = ""
    amount_inr: float
    customer_name: str = "New Card Member (Synthetic)"
    merchant_name: str = "New Merchant (Synthetic)"
    product_name: str = "Unspecified product"
    # A real dispute is always raised against a charge the customer can see on
    # their statement. When this is supplied the case attaches to that actual
    # transaction - and therefore to the real merchant, product, SKU, listing
    # image and reference description. Free-text intake is kept as a fallback,
    # but it produces a product with no reference data, which measurably
    # weakens the decision (see create_dispute).
    transaction_id: str | None = None


CLAIM_BY_CATEGORY = {"QD": "damage", "NR": "non_receipt", "BA": "duplicate",
                     "FR": "fraud", "AR": "fraud", "SP": "service",
                     "CR": "cancellation"}


@router.post("/api/disputes")
def create_dispute(body: DisputeIntake, actor: Actor = Depends(resolve_actor)):
    """Dispute intake: create the case, then start resolving it immediately.

    Two changes from the original behaviour, both about who drives the system.

    A CARD MEMBER MAY NOW FILE. Intake was analyst-only, which meant a customer
    could not raise their own dispute - the person the product exists for was
    the one role that could not use it.

    THE ENGINE STARTS ON FILING. Resolution used to wait for an analyst to open
    the case and press a button, so nothing happened to a dispute until a human
    noticed it, and the analyst's queue was raw complaints rather than reasoned
    recommendations. The pipeline now runs in the background and this returns
    immediately; progress is available from /api/disputes/{id}/progress.
    """
    if not (actor.is_analyst or actor.is_card_member):
        raise HTTPException(403, "only a card member or an analyst may file a dispute")
    conn = _conn()
    # Only free-text intake needs an amount from the caller; filing against a
    # real charge takes the amount from the charge itself.
    if not body.transaction_id and body.amount_inr <= 0:
        raise HTTPException(400, "amount must be positive")
    from ..engines import classifier
    quick = classifier.run(body.description, body.dropdown_selection or None)
    cat = quick["category"]
    # A card member files against their own account; analyst intake (the demo
    # filing desk) still mints a synthetic one. Otherwise a customer's own
    # dispute would not appear in their own case list.
    cm_id = actor.card_member_id if actor.is_card_member and actor.card_member_id \
        else f"CM-N{uuid.uuid4().hex[:6]}"
    did = f"D-N{uuid.uuid4().hex[:8]}"
    now = db.now_iso()

    txn = None
    if body.transaction_id:
        txn = db.q1(conn, "SELECT * FROM transactions WHERE id=?", (body.transaction_id,))
        if not txn:
            raise HTTPException(404, "transaction not found")
        # A card member may only dispute a charge on their own account.
        if actor.is_card_member and txn["card_member_id"] != actor.card_member_id:
            raise HTTPException(403, "that charge is not on your account")

    if txn:
        # Attach to the REAL charge. The case inherits the merchant, the product
        # record, its SKU, its listing image and its reference description - so
        # image analysis has a reference to compare against and the product
        # condition dimension (the heaviest one, 0.30) can actually be assessed.
        m_id, p_id, t_id = txn["merchant_id"], txn["product_id"], txn["id"]
        amount = float(txn["amount_inr"])
    else:
        # Free-text intake: no reference data exists for this purchase, so
        # image analysis has only the description to compare against. That is a
        # genuinely weaker position and the decision will reflect it - the
        # engine is not told to pretend otherwise.
        #
        # REUSE AN EXISTING MERCHANT WHERE THE NAME MATCHES. Typing "ElectroMart"
        # used to mint a second, unrelated ElectroMart with a new id, so the
        # dispute landed on a merchant nobody could sign in as and the real
        # ElectroMart never heard about it. Names are compared on their letters
        # and digits alone, so "Electro Mart" and "electromart" find the same
        # shop.
        p_id, t_id = f"P-N{uuid.uuid4().hex[:6]}", f"T-N{uuid.uuid4().hex[:6]}"
        amount = body.amount_inr

        def _key(n: str) -> str:
            return "".join(ch for ch in (n or "").lower() if ch.isalnum())

        typed = _key(body.merchant_name)
        existing = next((m for m in db.q(conn, "SELECT id, name FROM merchants")
                         if _key(m["name"]) == typed), None) if typed else None
        if existing:
            m_id = existing["id"]
        else:
            m_id = f"M-N{uuid.uuid4().hex[:6]}"
            conn.execute("INSERT INTO merchants VALUES (?,?,?,?,?)",
                         (m_id, body.merchant_name, "General", 3.0, 0.7))
        # SKU is NULL, not "SKU-P-N635757".
        #
        # Free-text intake used to mint a placeholder from the product id. It
        # looks exactly like a catalogue code, so the document reader compared a
        # merchant's genuine "BT-BOAT-NVY-09" against it and reported a MISMATCH
        # - a contradiction with a string the system had invented seconds
        # earlier, that no merchant ever printed. Once contradictions became
        # decisive, that meant EVERY free-text dispute auto-approved on a
        # phantom. Not knowing the SKU is the truth; verify() already reports an
        # absent record as "not_present" and draws no inference from it.
        conn.execute("INSERT INTO products VALUES (?,?,?,?,?,?,?)",
                     (p_id, m_id, body.product_name, None, amount, None,
                      # The customer named the item; using their words beats the
                      # literal string "synthetic intake", which matched nothing
                      # and dragged every self-filed case to an escalation.
                      body.product_name))
        conn.execute("INSERT INTO transactions VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                     (t_id, cm_id, m_id, p_id, amount, "INR", now,
                      f"AUTH-{uuid.uuid4().hex[:6]}", "online", "known-device", "Delhi", 1))

    conn.execute("INSERT OR IGNORE INTO card_members VALUES (?,?,?,?,?)",
                 (cm_id, body.customer_name, "2024-01-01", "Delhi", "ne•••@example.com"))

    def _add_evidence(item, kind, source, title, data, asset_path=None, verified=1):
        conn.execute(
            "INSERT INTO evidence (id, dispute_id, item, kind, source, title, asset_path, "
            "data_json, verified, acquired_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (f"EV-{uuid.uuid4().hex[:10]}", did, item, kind, source, title,
             asset_path, db.jdumps(data), verified, now))

    if txn:
        # Records the system ALREADY HOLDS become evidence at filing time. A real
        # issuer does not ask a customer to produce the courier's delivery scan
        # or the merchant's published return policy - it has them. Leaving them
        # out made every self-filed case look evidentially empty: the decision
        # read "no delivery record" and "no return policy on file" for a
        # transaction whose shipment and policy rows were sitting in the same
        # database. Nothing here is invented; each row is copied from a record
        # that predates the dispute, and is marked with where it came from.
        ship = db.q1(conn, "SELECT * FROM shipments WHERE transaction_id=?", (t_id,))
        if ship:
            _add_evidence(
                "delivery_confirmation", "structured", "carrier",
                f"{ship['carrier']} delivery record",
                {"carrier": ship["carrier"], "tracking_no": ship["tracking_no"],
                 "status": ship["status"], "delivered_at": ship["delivered_at"],
                 "delivery_city": ship["delivery_city"],
                 "near_registered_address": bool(ship["gps_near_address"]),
                 "signed": bool(ship["signed"]),
                 "provenance": "carrier record on file at filing"},
                verified=1 if ship["status"] == "DELIVERED" else 0)

        pol = db.q1(conn, "SELECT * FROM policies WHERE merchant_id=?", (m_id,))
        if pol:
            _add_evidence(
                "return_policy", "document", "merchant", pol["title"],
                {"summary": pol["summary"], "supports_claim": bool(pol["supports_claim"]),
                 "window_days": pol["window_days"], "kind": pol["kind"],
                 "provenance": "merchant's published policy on file at filing"})

        prod = db.q1(conn, "SELECT * FROM products WHERE id=?", (p_id,)) if p_id else None
        if prod and prod["listing_image"]:
            # The reference image - what the item is SUPPOSED to look like. Stage
            # A compares the customer's photograph against this; the pipeline
            # deliberately never scores it for damage itself.
            _add_evidence(
                "product_listing", "image", "merchant",
                f"Listing image - {prod['name']}",
                {"sku": prod["sku"], "reference_description": prod["reference_description"],
                 "provenance": "merchant catalogue record at filing"},
                asset_path=prod["listing_image"])
    conn.execute(
        "INSERT INTO disputes (id, case_no, card_member_id, merchant_id, transaction_id, description, "
        "dropdown_selection, status, filed_at, network, amount_at_risk, curated, demo_key, ctx_json, "
        "integrity_ctx_json) VALUES (?,?,?,?,?,?,?,?,?,?,?,0,'intake',?,?)",
        (did, f"D-2026-N{uuid.uuid4().hex[:5]}", cm_id, m_id, t_id, body.description,
         body.dropdown_selection, "FILED", now, "AMEX", amount,
         # No `merchant_doc_items` here. It used to be pinned to
         # ["merchant_packaging_qc"] for every QD dispute, decided from a quick
         # classification HINT before the real classifier had run - and QD-04
         # asks the merchant for a QC record and warranty terms, never packaging
         # QC. A merchant who uploaded everything requested was scored "0/1
         # provided". The decision engine now derives it from the same
         # requirements the parties were shown (decision.merchant_doc_items).
         db.jdumps({"claim": CLAIM_BY_CATEGORY.get(cat, "damage"),
                    "amount_at_risk": amount}),
         db.jdumps({"prior_disputes_90d": 0, "merchant_dispute_rate_pct": 3.0, "txn_hour": 12,
                    "device_known": True, "location_matches": True, "prior_cm_merchant_disputes": 0})))

    # The description IS the card member's statement, and `customer_statement`
    # is a critical default for every dispute type (configuration/evidence_rules
    # .yaml). Without this row the engine turns round and asks the customer for
    # a statement they just wrote, and - because the item is critical - refuses
    # to decide until they repeat themselves. Record what they actually said.
    conn.execute(
        "INSERT INTO evidence (id, dispute_id, item, kind, source, title, asset_path, "
        "data_json, verified, acquired_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
        (f"EV-{uuid.uuid4().hex[:10]}", did, "customer_statement", "structured",
         "card_member", "Card member statement", None,
         db.jdumps({"statement": body.description, "timely_filing": True,
                    "filed_via": "self-service intake"}), 1, now))
    conn.commit()
    from ..services import audit
    audit.log(conn, actor.role, "dispute_filed", "dispute", did,
              after={"amount": amount, "transaction": t_id,
                     "attached_to_real_charge": bool(txn)}, reason="Intake")

    from ..services import jobs, notifications
    dispute_row = db.q1(conn, "SELECT * FROM disputes WHERE id=?", (did,))
    notifications.emit(conn, "dispute_filed", dispute_row,
                       f"{body.customer_name} filed a {amount:,.0f} INR dispute "
                       f"against {body.merchant_name}. Evidence has been requested "
                       f"from both parties.")
    notifications.emit(conn, "resolution_started", dispute_row,
                       "We've received your dispute. We're working out what "
                       "evidence is needed and will tell you in a moment exactly "
                       "what to send and by when.")
    # INTAKE only. Filing classifies the dispute, maps the reason code, works
    # out what it requires and asks both parties for it - then stops. Running
    # the assessment here would weigh a case whose evidence nobody has been
    # asked for yet, which is how every self-filed dispute ended up escalated.
    job = jobs.start(did, phase="intake")
    audit.log(conn, "system", "intake_started_automatically", "dispute", did,
              after={"job": job["status"], "phase": "intake"},
              reason="Filing starts intake; assessment waits for the evidence")
    conn.commit()

    from .auth_helpers import merchant_handoff   # noqa: E402  (local import)
    return {"id": did, "status": "FILED", "resolution": job, "phase": "intake",
            "quick_classification_hint": quick["type_code"],
            "hint_confidence": quick["confidence"],
            # Which shop was told, and - because this is a demo where one person
            # plays every part - how to sign in as them and answer.
            "merchant": merchant_handoff(conn, m_id)}


@router.get("/api/my/transactions")
def my_transactions(actor: Actor = Depends(resolve_actor)):
    """Recent charges on this card member's account, for the filing screen.

    Disputes are raised against a charge, not typed from memory. Returning the
    real transaction lets the case inherit the merchant, product, SKU, listing
    image and reference description - which is what gives the vision engine
    something to compare a damage photograph against.
    """
    if not actor.is_card_member:
        raise HTTPException(403, "card member only")
    conn = _conn()
    rows = db.q(conn, """
        SELECT t.id, t.amount_inr, t.txn_ts, t.channel, t.auth_code,
               m.id AS merchant_id, m.name AS merchant_name,
               p.id AS product_id, p.name AS product_name, p.sku,
               p.listing_image IS NOT NULL AS has_reference,
               (SELECT COUNT(*) FROM disputes d WHERE d.transaction_id = t.id) AS disputes
          FROM transactions t
          JOIN merchants m ON m.id = t.merchant_id
     LEFT JOIN products  p ON p.id = t.product_id
         WHERE t.card_member_id = ?
      ORDER BY t.txn_ts DESC LIMIT 40""", (actor.card_member_id,))
    return {"count": len(rows), "transactions": rows}


@router.get("/api/cases")
def list_cases(portal: str | None = None, curated: bool = False,
               actor: Actor = Depends(resolve_actor)):
    """Role-scoped list. Analyst = all; merchant/card_member = only their own.
    Filtering is applied server-side in SQL."""
    rows = store.list_cases(_conn(), portal=portal, curated_only=curated, actor=actor)
    return {"count": len(rows), "cases": rows, "role": actor.role, "synthetic_data": True}


@router.get("/api/cases/{case_id}")
def case_detail(case_id: str, actor: Actor = Depends(resolve_actor)):
    """Full bundle, but only if the actor owns the dispute (else uniform 404)."""
    bundle = store.case_bundle(_conn(), case_id, actor=actor)
    if not bundle:
        raise HTTPException(404, "case not found")
    return bundle


@router.get("/api/cases/by-demo/{demo_key}")
def case_by_demo_key(demo_key: str, actor: Actor = Depends(resolve_actor)):
    row = db.q1(_conn(), "SELECT id FROM disputes WHERE demo_key=?", (demo_key,))
    if not row:
        raise HTTPException(404, "demo case not found")
    bundle = store.case_bundle(_conn(), row["id"], actor=actor)
    if not bundle:
        raise HTTPException(404, "demo case not found")
    return bundle


@router.post("/api/demo/cases/{demo_key}/reset")
def reset_demo_case(demo_key: str, actor: Actor = Depends(resolve_actor)):
    """Put a curated demo case back to its seeded state. Analyst only.

    A curated case is stateful - a merchant response adds evidence, an override
    rewrites the action - so it is pristine exactly once and every rehearsal
    degrades the thing being rehearsed. This makes a demo repeatable and an
    end-to-end run idempotent. Curated cases only: a real dispute is a record of
    something that happened.
    """
    from ..services import access, demo_reset
    access.ensure_analyst(actor)
    out = demo_reset.reset(_conn(), demo_key)
    if not out.get("reset"):
        raise HTTPException(404, out.get("reason", "could not reset"))
    return out


@router.get("/api/demo/cases")
def demo_cases(actor: Actor = Depends(resolve_actor)):
    """Curated demo scenarios — analyst-only (lists cases across all parties).
    Data-driven (works for any number of curated cases - nothing here is
    hard-coded to a fixed count)."""
    from ..services import access
    access.ensure_analyst(actor)
    rows = db.q(_conn(),
                "SELECT d.id, d.demo_key, d.case_no, d.description, d.internal_type, d.status, "
                "d.decision_action, cm.name AS customer_name, m.name AS merchant_name, t.amount_inr "
                "FROM disputes d JOIN card_members cm ON cm.id=d.card_member_id "
                "JOIN merchants m ON m.id=d.merchant_id JOIN transactions t ON t.id=d.transaction_id "
                "WHERE d.curated=1 ORDER BY d.case_no")
    return {"count": len(rows), "cases": rows, "role": actor.role}


@router.get("/api/disputes/{dispute_id}/progress")
def resolution_progress(dispute_id: str, actor: Actor = Depends(resolve_actor)):
    """How far automatic resolution has got. Safe for any party to the dispute.

    Poll this while the engine runs; it is what lets a card member watch their
    own case progress and an analyst see work arriving already done.
    """
    conn = _conn()
    dispute = db.q1(conn, "SELECT * FROM disputes WHERE id=?", (dispute_id,))
    access.ensure_can_view(dispute, actor)
    from ..services import jobs
    job = jobs.status(dispute_id)
    if job is not None:
        return job

    # No job in memory. That is not the same as nothing having happened: worker
    # state is per-process and is lost on restart, while the database remembers.
    # Reading the answer off the dispute row is what stops a case that is
    # genuinely waiting for evidence from rendering as "nothing started" - the
    # bug where the customer saw a status only if they had not reloaded.
    decided = bool(dispute.get("decision_action"))
    status_col = dispute.get("status") or ""
    awaiting = status_col in ("AWAITING_EVIDENCE", "REQUESTED_EVIDENCE") and not decided
    classified = bool(dispute.get("internal_type"))
    return {
        "dispute_id": dispute_id,
        "status": "done" if (decided or awaiting or classified) else "not_started",
        "phase": "assessment" if decided else "intake",
        "action": dispute.get("decision_action"),
        "stage": "Action" if decided else ("Evidence Requested" if awaiting else None),
        "stage_index": 12 if decided else (5 if awaiting else 0),
        "total_stages": 12 if decided else 5,
        "progress": 1.0 if (decided or awaiting) else 0.0,
        "elapsed_s": None, "error": None,
        "source": "database",   # say where this came from, not just what it says
    }


@router.get("/api/disputes/{dispute_id}/readiness")
def evidence_readiness(dispute_id: str, actor: Actor = Depends(resolve_actor)):
    """Who the case is waiting on, what they owe, and how long they have left.

    This is the state between filing and assessment: the engine has classified
    the dispute and asked both sides for evidence, and is doing nothing further
    until it arrives or the clocks run out. Any party to the dispute may see it.
    """
    conn = _conn()
    dispute = db.q1(conn, "SELECT * FROM disputes WHERE id=?", (dispute_id,))
    access.ensure_can_view(dispute, actor)
    from ..services import intake
    return intake.readiness(conn, dispute)


@router.post("/api/disputes/{dispute_id}/resolve")
def start_resolution(dispute_id: str, force: bool = False,
                     actor: Actor = Depends(resolve_actor)):
    """Weigh the case now, if it is ready.

    Normally nothing needs to call this: assessment starts by itself when both
    parties have supplied what was asked of them, or when their deadlines pass.
    It is here for the analyst, who may always decide a case is ready to weigh -
    and `force` is restricted to them, because letting either party skip the
    other's response window would defeat the point of having one.
    """
    conn = _conn()
    dispute = db.q1(conn, "SELECT * FROM disputes WHERE id=?", (dispute_id,))
    access.ensure_can_view(dispute, actor)
    if force and not actor.is_analyst:
        raise HTTPException(403, "only an analyst may assess before the "
                                 "response windows close")
    from ..services import intake
    return intake.advance(conn, dispute_id, force=force)


@router.get("/api/ops/queue")
def queue_health(actor: Actor = Depends(resolve_actor)):
    """Resolution queue health. Analyst-only; feeds the operations view."""
    access.ensure_analyst(actor)
    from ..services import jobs
    return jobs.queue_health()


@router.get("/api/notifications")
def notification_feed(actor: Actor = Depends(resolve_actor)):
    """This actor's notifications. Scoped exactly like case access."""
    from ..services import notifications
    conn = _conn()
    items = notifications.feed(conn, actor)
    return {"count": len(items), "unread": sum(1 for n in items if not n["read"]),
            "notifications": items}


@router.post("/api/notifications/{notification_id}/read")
def mark_notification_read(notification_id: str, actor: Actor = Depends(resolve_actor)):
    from ..services import notifications
    conn = _conn()
    if not notifications.mark_read(conn, actor, notification_id):
        raise HTTPException(404, "notification not found")
    return {"ok": True}


@router.get("/api/ops/outbox")
def email_outbox(actor: Actor = Depends(resolve_actor)):
    """Every email the system would have sent, whether or not SMTP is configured.

    Analyst-only. Exists so mail can be demonstrated and reviewed without an
    inbox, and so exactly what each party was told can be read back.
    """
    access.ensure_analyst(actor)
    from ..services import mailer
    return {"smtp_configured": mailer.is_configured(),
            "delivery": mailer.delivery_status(),
            "messages": mailer.outbox()}
