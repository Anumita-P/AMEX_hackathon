"""The gate between filing and assessment.

Filing used to run the whole pipeline, which meant the engine scored a case
before either party had been asked for anything. It escalated every time - not
because the evidence was inconclusive, but because none had been requested. These
tests pin the corrected behaviour: intake asks, the case waits, assessment only
runs on evidence that actually arrived.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.services.auth import DEMO_PASSWORD  # noqa: E402


def _login(client, email):
    return client.post("/api/auth/login",
                       json={"email": email, "password": DEMO_PASSWORD}).json()["token"]


def _hdr(tok):
    return {"Authorization": f"Bearer {tok}"}


def _settle(client, tok, dispute_id, tries=200):
    """Wait for the background intake job. Filing returns immediately by design,
    so a test that reads the case straight away races the worker thread."""
    import time
    for _ in range(tries):
        p = client.get(f"/api/disputes/{dispute_id}/progress", headers=_hdr(tok)).json()
        if p["status"] in ("done", "failed"):
            return p
        time.sleep(0.05)
    raise AssertionError("intake did not finish")


def _file_dispute(client, tok):
    txns = client.get("/api/my/transactions", headers=_hdr(tok)).json()["transactions"]
    free = [t for t in txns if not t["disputes"]]
    assert free, "demo card members need undisputed charges (scripts/seed_purchases.py)"
    pick = free[0]
    r = client.post("/api/disputes", headers=_hdr(tok), json={
        "description": "The item arrived with the casing cracked through and the "
                       "hinge snapped off. The carton was crushed on one corner.",
        "dropdown_selection": "damaged",
        "transaction_id": pick["id"],
        "amount_inr": pick["amount_inr"],
        "customer_name": "Test Card Member",
        "merchant_name": pick["merchant_name"],
        "product_name": pick["product_name"],
    })
    assert r.status_code == 200, r.text
    filed = r.json()
    _settle(client, tok, filed["id"])
    return filed, pick


def test_filing_runs_intake_not_assessment(client):
    """Filing must classify and ask - never decide."""
    tok = _login(client, "rahul@example.com")
    filed, _ = _file_dispute(client, tok)
    assert filed["phase"] == "intake"

    case = client.get(f"/api/cases/{filed['id']}", headers=_hdr(tok)).json()["dispute"]
    assert case["decision_action"] is None, \
        "a dispute must not be decided before anyone has supplied evidence"
    assert case["decision_score"] is None
    # Intake still did its job: the case knows what it is.
    assert case["internal_type"], "intake should have classified the dispute"
    assert case["status"] == "AWAITING_EVIDENCE"


def test_both_parties_are_asked_with_their_own_clock(client):
    tok = _login(client, "arjun@example.com")
    filed, _ = _file_dispute(client, tok)

    r = client.get(f"/api/disputes/{filed['id']}/readiness", headers=_hdr(tok))
    assert r.status_code == 200
    state = r.json()

    assert set(state["parties"]) == {"card_member", "merchant"}
    assert not state["may_assess"], "nothing has been supplied yet"

    cm = state["deadlines"]["card_member"]
    assert cm["window"] == "24 hours"
    # The card member's window is OUR policy. It must never claim to be a rule.
    assert cm["basis"] == "service policy"
    assert "not an American Express regulation" in cm["note"]

    m = state["deadlines"]["merchant"]
    assert m["basis"] in ("retrieved", "fallback")
    if m["basis"] == "retrieved":
        # A retrieved window has to say where it came from, or it is just a
        # number wearing a citation's clothes.
        assert m["citation"] and m["quote"]
        assert m["days_left"] >= 1
    else:
        assert "20-day" in (m["note"] or ""), "the fallback must be the longer window"


def test_assessment_waits_for_the_other_side(client, conn):
    """One party finishing does not close the case on the other."""
    from app.services import intake
    from app import db

    tok = _login(client, "priya@example.com")
    filed, _ = _file_dispute(client, tok)
    dispute = db.q1(conn, "SELECT * FROM disputes WHERE id=?", (filed["id"],))

    state = intake.readiness(conn, dispute)
    assert "merchant" in state["waiting_on"] or "card_member" in state["waiting_on"]

    started = intake.advance(conn, filed["id"])
    assert started["started"] is False
    assert "waiting for" in started["reason"]


def test_only_an_analyst_may_assess_early(client):
    tok = _login(client, "meera@example.com")
    filed, _ = _file_dispute(client, tok)

    # A card member forcing an assessment would deny the merchant the response
    # window the regulations give them.
    r = client.post(f"/api/disputes/{filed['id']}/resolve?force=true", headers=_hdr(tok))
    assert r.status_code == 403

    analyst = _login(client, "analyst@example.com")
    r = client.post(f"/api/disputes/{filed['id']}/resolve?force=true", headers=_hdr(analyst))
    assert r.status_code == 200
    assert r.json()["started"] is True


def test_merchant_window_is_read_from_the_rulebook():
    """Amex Merchant Regulations 5.5: 20 days generally, 10 in India, 5 in Argentina.

    Skipped when the rule index is not built - the fallback path is covered by
    the deadline assertions above.
    """
    import pytest
    from app.engines import deadlines
    from app.rag.factory import get_rule_index

    if get_rule_index() is None:
        pytest.skip("rule index not built in this environment")

    base = {"network": "AMEX", "txn_ts": "2026-08-14"}
    india = deadlines.merchant_window({**base, "jurisdiction": "IN"})
    if india["basis"] != "retrieved":
        pytest.skip("response-timeframe clause not present in this corpus")

    assert india["days"] == 10, "5.5c gives an Indian merchant ten days, not twenty"
    assert "India" in india["quote"]
    assert deadlines.merchant_window({**base, "jurisdiction": "AR"})["days"] == 5
    # An unlisted jurisdiction falls through to the general clause.
    assert deadlines.merchant_window({**base, "jurisdiction": "US"})["days"] == 20



def _backdate(conn, dispute_id, when):
    """Age a dispute so its evidence windows have closed.

    Both the filing and the clock anchors move: `deadlines.for_dispute` reads
    the anchor that started each window and only falls back to `filed_at` when
    no anchor was ever stamped, so a test that ages the filing alone would be
    aging something the deadline no longer consults.
    """
    from app import db
    from app.services import clocks
    row = db.q1(conn, "SELECT ctx_json FROM disputes WHERE id=?", (dispute_id,))
    ctx = db.jloads(row.get("ctx_json")) or {}
    existing = ctx.get("clocks") if isinstance(ctx.get("clocks"), dict) else {}
    ctx["clocks"] = {k: when for k in
                     (set(existing) | {clocks.EVIDENCE_REQUESTED})}
    conn.execute("UPDATE disputes SET filed_at=?, ctx_json=? WHERE id=?",
                 (when, db.jdumps(ctx), dispute_id))
    conn.commit()


def test_silence_does_not_stall_the_case(client, conn):
    """A party who ignores the request cannot freeze the dispute forever.

    Once a window closes the case is weighed on what actually arrived, and the
    burden-of-proof rules in the decision engine handle the gap. Simulated by
    backdating the filing rather than waiting ten days.
    """
    from app import db
    from app.services import intake

    tok = _login(client, "kabir@example.com")
    filed, _ = _file_dispute(client, tok)

    dispute = db.q1(conn, "SELECT * FROM disputes WHERE id=?", (filed["id"],))
    assert not intake.readiness(conn, dispute)["may_assess"]

    # Both windows are now long past. The clocks are anchored on the events that
    # start them, not on filing, so backdating the filing alone would no longer
    # move them - the anchors are what has to be aged.
    _backdate(conn, filed["id"], "2026-01-01T09:00:00Z")

    dispute = db.q1(conn, "SELECT * FROM disputes WHERE id=?", (filed["id"],))
    state = intake.readiness(conn, dispute)
    assert state["may_assess"], "expired windows must release the case"
    assert "deadline passed" in state["reason"]
    # The card member's window has certainly closed. The merchant's is only
    # running if the card member finished first; here they never did, so the
    # merchant was never put on the clock and their failure is not what decides
    # this case - the card member's is.
    assert state["parties"]["card_member"]["deadline"]["expired"]


def test_sweep_moves_expired_cases_without_anyone_asking(client, conn):
    from app import db
    from app.services import intake

    tok = _login(client, "sara@example.com")
    filed, _ = _file_dispute(client, tok)
    _backdate(conn, filed["id"], "2026-01-01T09:00:00Z")

    out = intake.sweep(conn)
    assert filed["id"] in out["started"]

    # And it is idempotent: a second sweep must not queue the case again.
    again = intake.sweep(conn)
    assert filed["id"] not in again["started"]


def test_a_merchant_the_system_has_never_seen_can_still_sign_in(client):
    """Free-text filing must produce a merchant who can actually respond.

    Intake mints a merchant record for a shop the customer typed in. DEMO_ACCOUNTS
    is a fixed list built at import, so no account existed for that merchant:
    nobody could sign in as them, the evidence they owed could never arrive, and
    the case sat in AWAITING_EVIDENCE until its deadline expired. The customer was
    told "the merchant has been asked for a QC record" about a merchant with no
    way in.
    """
    from app.services.auth import DEMO_PASSWORD, merchant_login_email

    tok = _login(client, "rohan@example.com")
    r = client.post("/api/disputes", headers=_hdr(tok), json={
        "description": "The handset arrived with the screen cracked across the "
                       "front glass and a chip at the corner.",
        "dropdown_selection": "damaged",
        "transaction_id": None,
        "amount_inr": 18999,
        "customer_name": "Rohan Verma",
        "merchant_name": "Aperture Mobiles",       # not in the seed data
        "product_name": "Aperture A1 smartphone",
    })
    assert r.status_code == 200, r.text
    filed = r.json()
    _settle(client, tok, filed["id"])

    merchant = filed["merchant"]
    assert merchant["name"] == "Aperture Mobiles"
    assert merchant["demo_login"] == merchant_login_email("Aperture Mobiles")

    # The merchant can sign in...
    login = client.post("/api/auth/login",
                        json={"email": merchant["demo_login"], "password": DEMO_PASSWORD})
    assert login.status_code == 200, "a merchant created at intake must be able to sign in"
    mtok = login.json()["token"]
    assert login.json()["user"]["merchant_id"] == merchant["id"]

    # ...sees the dispute...
    cases = client.get("/api/cases", headers=_hdr(mtok)).json()["cases"]
    assert any(c["id"] == filed["id"] for c in cases), "the merchant must see it"

    # ...and is told what they owe.
    req = client.get(f"/api/cases/{filed['id']}/evidence-request",
                     headers=_hdr(mtok)).json()
    assert req["audience"] == "merchant"
    assert req["outstanding"], "the merchant must be given something to respond with"

    # The analyst sees it too, without it being a curated case.
    atok = _login(client, "analyst@example.com")
    seen = client.get("/api/cases", headers=_hdr(atok)).json()["cases"]
    assert any(c["id"] == filed["id"] for c in seen)


def test_a_typed_merchant_name_reuses_the_existing_shop(client):
    """Typing "ElectroMart" must not mint a second, unrelated ElectroMart."""
    tok = _login(client, "sara@example.com")
    r = client.post("/api/disputes", headers=_hdr(tok), json={
        "description": "The item arrived cracked along the casing and will not close.",
        "dropdown_selection": "damaged", "transaction_id": None,
        "amount_inr": 4999, "customer_name": "Sara Fernandes",
        "merchant_name": "electro mart",           # different spacing and case
        "product_name": "USB-C hub",
    })
    assert r.status_code == 200
    assert r.json()["merchant"]["id"] == "M-2001", \
        "a name that matches an existing merchant must attach to that merchant"


def test_typing_a_seeded_merchant_name_lands_in_their_real_portal(client):
    """The end the demo operator actually experiences.

    Filing free-text against "ElectroMart" must show up when you sign in as
    electromart@example.com — not in a second ElectroMart nobody can reach.
    """
    tok = _login(client, "aditi@example.com")
    r = client.post("/api/disputes", headers=_hdr(tok), json={
        "description": "The handset arrived with the screen cracked across the glass.",
        "dropdown_selection": "damaged", "transaction_id": None,
        "amount_inr": 18999, "customer_name": "Aditi Rao",
        "merchant_name": "ElectroMart", "product_name": "Vivo V29 5G smartphone",
    })
    filed = r.json()
    _settle(client, tok, filed["id"])
    assert filed["merchant"]["id"] == "M-2001"

    mtok = _login(client, "electromart@example.com")
    cases = client.get("/api/cases", headers=_hdr(mtok)).json()["cases"]
    assert any(c["id"] == filed["id"] for c in cases), \
        "the seeded ElectroMart must see a dispute filed against their name"

    # And the merchant's own alert points at their own portal.
    notes = client.get("/api/notifications", headers=_hdr(mtok)).json()["notifications"]
    mine = [n for n in notes if n["dispute_id"] == filed["id"]]
    assert mine and mine[0]["action_url"].startswith("/merchant/case/")


def test_document_parsing_survives_a_malformed_page():
    """A document that cannot be parsed must yield no fields, never an exception.

    "corner protectors, foam on all six faces" crashed the parser: the "rs,"
    inside "protectors," matched the Rupee abbreviation, the capture group took
    the bare comma, and float("") raised — inside the resolution pipeline, on a
    real merchant upload.
    """
    from app.ocr import fields as ocr_fields

    text = ("PRE-DISPATCH INSPECTION CERTIFICATE  Packaging: Retail box inside "
            "double-wall carton, 30mm foam on all six faces, corner protectors, "
            "fitted.  Released for dispatch: 22 Aug 2026")
    f = ocr_fields.parse(text)          # must not raise
    assert f.amounts == [], "a word ending in 'rs,' is not a currency amount"
    assert f.doc_type == "qc_record", \
        "PRE-DISPATCH INSPECTION CERTIFICATE is a QC record by any other name"


def test_a_sku_with_single_character_segments_is_read():
    """`SKU-P-N2fc9e3` is the format this system's own intake generates.

    The label-anchored pattern required two or more characters per segment, so a
    document printing the correct SKU under a correct label was read as having
    no SKU at all — it could neither corroborate nor contradict the order.
    """
    from app.ocr import fields as ocr_fields

    f = ocr_fields.parse("Item: Samsung Galaxy A22  SKU: SKU-P-N2fc9e3")
    assert f.skus == ["SKU-P-N2fc9e3"]
    assert "sku" in f.anchored, "a labelled SKU must be anchored, so it can assert a mismatch"

    # and the ordinary catalogue form still works
    g = ocr_fields.parse("Item Code: ELM-LPX-14-GRY")
    assert g.skus == ["ELM-LPX-14-GRY"]


def test_identical_values_in_different_case_are_not_a_contradiction():
    """A correct document must never be scored as contradicting the order.

    The record is upper-cased before comparison but the value read off the page
    is not, so a QC certificate printing the exact SKU on the order was reported
    as "document lists SKU-P-N2fc9e3; the order was SKU-P-N2FC9E3" — the same
    string — and corroboration went to -1.00 against a merchant who had supplied
    precisely the right paperwork.
    """
    from app.ocr import fields as ocr_fields
    from app.ocr import verify as ocr_verify

    # A REAL catalogue code. The original fixture used "SKU-P-N2fc9e3", which is
    # the placeholder shape intake used to mint - now correctly reported absent
    # rather than compared, so it could no longer exercise case-insensitivity.
    f = ocr_fields.parse("Item: Samsung Galaxy A22  SKU: sm-a22-blk-64  "
                         "Auth code AUTH-6df8af")
    v = ocr_verify.verify(f, {"auth_code": "AUTH-6DF8AF"},
                          {"sku": "SM-A22-BLK-64"}, None, 1.0)
    by = {c.name: c for c in v.checks}
    assert by["sku"].result == "match", by["sku"].detail
    assert by["auth_code"].result == "match", by["auth_code"].detail
    assert v.corroboration > 0


def test_more_evidence_is_never_requested_when_there_is_none_left_to_ask_for():
    """REQUEST_MORE_EVIDENCE has to be able to name what it wants.

    The action came straight out of the score band with no check that anything
    was outstanding, so a case where both parties had supplied every required
    item - and the balance simply landed between 0.20 and 0.40 - was told
    "evidence requested", with an empty list under it in both portals. The system
    asking for something it could not identify, from people who had already sent
    everything.

    Swept across severities and strengths so the assertion does not depend on one
    fixture happening to land in the band.
    """
    from app.engines import decision

    required = [{"item": "customer_photo", "source": "card_member", "critical": True},
                {"item": "merchant_qc_record", "source": "merchant", "critical": False}]
    seen_band, checked = False, 0
    for severity, sev_score in (("minor", 0.25), ("moderate", 0.6), ("severe", 0.9)):
        for strength in (0.3, 0.5, 0.7, 0.9):
            for conf in (0.5, 0.8, 0.95):
                scored = [
                    {"id": "EV-1", "item": "customer_photo", "kind": "image",
                     "source": "card_member", "verified": 1, "strength": strength,
                     "critical": True, "data": {},
                     "ai": {"verification": {"match": True, "category_consistent": True},
                            "damage": {"damaged": True, "severity": severity,
                                       "severity_score": sev_score, "confidence": conf}}},
                    {"id": "EV-2", "item": "merchant_qc_record", "kind": "document",
                     "source": "merchant", "verified": 1, "strength": 0.68,
                     "critical": False, "data": {}},
                ]
                collection = {"required": required, "available": list(required),
                              "missing": [], "missing_critical": [],
                              "weighted_completeness": 1.0, "completeness": 1.0}
                out = decision.run("QD", scored, collection,
                                   {"flag": False, "suspicion_score": 0.0},
                                   {"confidence": 0.8}, {"claim": "damage"})
                checked += 1
                if 0.20 <= out["score"] < 0.40:
                    seen_band = True
                    assert out["action"] == "ESCALATE_TO_ANALYST", (
                        f"score {out['score']:.3f} with nothing outstanding must "
                        f"escalate, got {out['action']}")
                    assert out["requirements_exhausted"], "and the reason must be stated"
                assert out["action"] != "REQUEST_MORE_EVIDENCE", (
                    f"nothing is missing, so nothing can be requested "
                    f"(score {out['score']:.3f})")

    assert checked > 0
    assert seen_band, "the sweep never produced a score in the request-evidence band"


def test_more_evidence_is_still_requested_when_something_is_actually_missing():
    """The action must survive where it makes sense."""
    from app.engines import decision

    required = [{"item": "customer_photo", "source": "card_member", "critical": True},
                {"item": "merchant_qc_record", "source": "merchant", "critical": False}]
    scored = [{"id": "EV-1", "item": "customer_photo", "kind": "image",
               "source": "card_member", "verified": 1, "strength": 0.5,
               "critical": True, "data": {},
               "ai": {"verification": {"match": True, "category_consistent": True},
                      "damage": {"damaged": True, "severity": "minor",
                                 "severity_score": 0.25, "confidence": 0.5}}}]
    collection = {"required": required, "available": [required[0]],
                  "missing": [required[1]], "missing_critical": [],
                  "weighted_completeness": 0.5, "completeness": 0.5}
    out = decision.run("QD", scored, collection,
                       {"flag": False, "suspicion_score": 0.0},
                       {"confidence": 0.8}, {"claim": "damage"})
    assert not out["requirements_exhausted"], \
        "the merchant QC record is outstanding, so there is something to ask for"


def test_a_photograph_filed_as_a_document_is_not_evidence():
    """A passport photo uploaded into the return-policy slot scored 0.65.

    OCR read it and reported char_count=0, confidence=0.0, doc_type=None — the
    reader said as plainly as it can that this is not a document — and the item
    still took the flat base reliability for "return_policy", because the score
    came from the item's NAME and the reading was never consulted.
    """
    from app.engines import document_engine, scoring

    verdict = document_engine.misfiling("return_policy", None, readable=False, char_count=0)
    assert verdict and verdict["problem"] == "not_a_document"

    ev = {"item": "return_policy", "kind": "upload", "source": "merchant",
          "verified": 0, "critical": False,
          "doc": {"available": True, "adjustment": 0.0, "misfiled": verdict}}
    assert scoring.score_item(ev)["strength"] <= 0.15, \
        "a file that is not a document cannot carry a document's reliability"

    # A real policy is unaffected.
    assert document_engine.misfiling("return_policy", "return_policy",
                                     readable=True, char_count=600) is None
    # And a document filed under the wrong item is caught too.
    wrong = document_engine.misfiling("return_policy", "delivery_record",
                                      readable=True, char_count=600)
    assert wrong and wrong["problem"] == "wrong_document"


def test_junk_in_the_burden_document_does_not_discharge_the_burden():
    """Uploading anything at all must not satisfy the merchant's obligation."""
    from app.engines import decision, scoring

    def run(misfiled):
        rows = [
            {"id": "E1", "item": "customer_damage_photo", "kind": "upload",
             "source": "card_member", "verified": 0, "critical": True, "data": {},
             "ai": {"verification": {"match": True, "category_consistent": True,
                                     "similarity": 0.42},
                    "damage": {"damaged": True, "severity": "severe",
                               "severity_score": 0.9, "confidence": 0.99}}},
            {"id": "E2", "item": "customer_statement", "kind": "structured",
             "source": "card_member", "verified": 1, "critical": True,
             "data": {"timely_filing": True}},
            {"id": "E3", "item": "merchant_packaging_qc", "kind": "upload",
             "source": "merchant", "verified": 0, "critical": False, "data": {},
             "doc": {"available": True, "adjustment": 0.0,
                     "misfiled": {"problem": "not_a_document",
                                  "detail": "no text found"} if misfiled else None}},
        ]
        required = [{"item": "customer_damage_photo", "source": "card_member", "critical": True},
                    {"item": "customer_statement", "source": "card_member", "critical": True},
                    {"item": "merchant_packaging_qc", "source": "merchant", "critical": False}]
        collection = {"required": required, "available": required, "missing": [],
                      "missing_critical": [], "weighted_completeness": 1.0,
                      "completeness": 1.0}
        return decision.run("QD", scoring.score_all(rows), collection,
                            {"flag": False, "suspicion_score": 0.0},
                            {"confidence": 0.85}, {"claim": "damage"})

    good = run(False)
    junk = run(True)
    assert good["contributions"]["merchant_documentation"]["signal"] < 0, \
        "a real QC record discharges the burden and leans to the merchant"
    assert junk["contributions"]["merchant_documentation"]["signal"] > 0, \
        "junk does not discharge it, and the burden then leans to the card member"
    assert junk["score"] > good["score"]


def test_a_minted_placeholder_is_never_a_contradiction():
    """Free-text intake has no SKU, and inventing one poisons every comparison.

    Intake minted "SKU-P-N635757" from the product id. It looks exactly like a
    catalogue code, so a merchant's genuine "BT-BOAT-NVY-09" was reported as
    CONTRADICTING the order - against a string the system had invented seconds
    earlier and no merchant could ever print. Once contradictions became
    decisive, every free-text dispute auto-approved on that phantom.
    """
    from app.ocr import fields as ocr_fields
    from app.ocr import verify as ocr_verify

    assert ocr_verify.is_placeholder("SKU-P-N635757")
    assert not ocr_verify.is_placeholder("BT-BOAT-NVY-09")

    f = ocr_fields.parse("Item: Bata boat shoe  SKU: BT-BOAT-NVY-09")
    v = ocr_verify.verify(f, {}, {"sku": "SKU-P-N635757"}, None, 1.0)
    sku = next(c for c in v.checks if c.name == "sku")
    assert sku.result == "not_present", \
        "a genuine catalogue code cannot contradict a placeholder we invented"


def test_a_closed_window_actually_closes(client, conn):
    """A party cannot upload their way out of a deadline they missed.

    Nothing checked this. Every upload calls `intake.advance`, so a late file
    re-ran the assessment and changed the decision: a merchant could let the
    window pass, read the AUTO_APPROVE that followed from their silence, and
    then upload. That makes the deadline advisory, and the deadline is the only
    thing stopping one party freezing a dispute by saying nothing.
    """
    import base64
    from app import db

    tok = _login(client, "meera@example.com")
    filed, _ = _file_dispute(client, tok)
    _backdate(conn, filed["id"], "2026-01-01T09:00:00Z")

    body = {"dispute_id": filed["id"], "filename": "late.txt",
            "content_b64": base64.b64encode(b"late evidence").decode(),
            "item": "customer_photo", "title": "late"}
    r = client.post("/api/evidence/upload", json=body,
                    headers={"Authorization": f"Bearer {tok}"})
    assert r.status_code == 409
    assert r.json()["detail"]["error"] == "response_window_closed"

    # The analyst is not a party and is on no clock - they may always accept
    # late evidence, on the record.
    an = _login(client, "analyst@example.com")
    r2 = client.post("/api/evidence/upload", json=body,
                     headers={"Authorization": f"Bearer {an}"})
    assert r2.status_code == 200


def test_a_warranty_cannot_satisfy_the_return_policy_slot():
    """The type is a fact; whether it fits the slot is a decision in a table.

    The reader used to be told which slot the file went into before it was
    asked what the file was, and answered accordingly: one warranty document
    came back typed return_policy in the return-policy slot and sales_receipt
    in the delivery-confirmation slot. An agreeable `accepted` flag must not be
    able to put a warranty into the return-policy requirement.
    """
    from app.engines import document_engine

    class Reading:
        confidence = 0.99
        is_document = True
        accepted = True                     # the model was happy with it
        doc_type = "warranty_terms"         # ...but named what it actually is
        doc_type_label = "warranty terms"
        accept_reason = ""
        method = "gemini:test"

    verdict = document_engine.misfiling_from_reading("return_policy", Reading())
    assert verdict is not None
    assert verdict["problem"] == "wrong_document"
    assert verdict["reads_as"] == "warranty_terms"
    assert "return policy" in verdict["detail"]


def test_a_real_return_policy_still_passes():
    from app.engines import document_engine

    class Reading:
        confidence = 0.99
        is_document = True
        accepted = True
        doc_type = "return_policy"
        doc_type_label = "return policy"
        accept_reason = ""
        method = "gemini:test"

    assert document_engine.misfiling_from_reading("return_policy", Reading()) is None


def test_the_listing_slot_expects_a_listing():
    from app.engines import document_engine

    class Reading:
        confidence = 0.99
        is_document = True
        accepted = True
        doc_type = "warranty_terms"
        doc_type_label = "warranty terms"
        accept_reason = ""
        method = "gemini:test"

    assert document_engine.misfiling_from_reading("product_listing", Reading()) is not None


def test_the_obvious_type_name_satisfies_its_own_requirement():
    """A correct file must not be turned away because of a vocabulary mismatch.

    A merchant uploaded a real delivery confirmation. The reader typed it
    delivery_confirmation, which is exactly right, and the gate rejected it -
    the hand-written set held delivery_record and shipping_record and nobody
    had added the obvious one.
    """
    from app.engines import document_engine

    expected = document_engine.expected_types("delivery_confirmation")
    assert "delivery_confirmation" in expected      # the item's own name
    assert "shipping_record" in expected            # and the curated synonym

    class Reading:
        confidence = 0.99
        is_document = True
        accepted = True
        doc_type = "delivery_confirmation"
        doc_type_label = "delivery confirmation"
        accept_reason = ""
        method = "gemini:test"

    assert document_engine.misfiling_from_reading("delivery_confirmation", Reading()) is None
    # ...and the check still has teeth
    Reading.doc_type = "warranty_terms"
    assert document_engine.misfiling_from_reading("delivery_confirmation", Reading()) is not None


def test_a_corrected_requirement_takes_effect_on_evidence_already_on_file():
    """The reading is saved; the slot decision is made fresh.

    The verdict used to be frozen onto the row, so a file rejected under a rule
    that was later corrected stayed rejected until it was uploaded again.
    """
    from app.engines import evidence_engine

    row = {
        "item": "delivery_confirmation",
        "acquired_at": "2026-08-25T08:56:16Z",
        "ai_analysis": {"document": {
            "doc_type": "delivery_confirmation",     # what the reader saw
            "char_count": 420,
            "misfiled": {"problem": "wrong_document",  # a stale verdict
                         "detail": "rejected under the old rule"},
        }},
    }
    assert evidence_engine.rejection(row) is None


def test_the_newest_rejection_is_the_one_reported():
    """A party who has uploaded three times needs the reason for the last one."""
    from app.engines import evidence_engine

    def row(when, reads_as):
        return {"item": "return_policy", "acquired_at": when,
                "ai_analysis": {"document": {
                    "doc_type": reads_as, "char_count": 100,
                    "misfiled": {"problem": "not_a_document",
                                 "detail": f"reads as {reads_as}"}}}}

    out = evidence_engine.collect(
        [{"item": "return_policy", "source": "merchant", "critical": False}],
        [row("2026-08-25T07:00:00Z", "warranty_terms"),
         row("2026-08-25T09:00:00Z", "tax_invoice")])
    assert "tax_invoice" in out["missing"][0]["rejected"]["detail"]


def test_the_party_is_told_what_to_send_not_what_they_got_wrong():
    """One short sentence, the same whatever went wrong.

    The reader's account of what the file actually is - "a photograph of a
    damaged phone", "a Warranty and Policy Terms" - is useful to an analyst and
    stays on the record, but reading it back to the person who uploaded it tells
    them about their mistake instead of about the fix.
    """
    from app.engines import document_engine

    class Reading:
        confidence = 0.99
        is_document = True
        accepted = True
        doc_type = "warranty_terms"
        doc_type_label = "Warranty and Policy Terms"
        accept_reason = "this is a warranty, not a delivery confirmation"
        method = "gemini:test"

    v = document_engine.misfiling_from_reading("delivery_confirmation", Reading())
    assert v["detail"] == ("This is not the delivery confirmation we asked for. "
                           "Please upload the correct file.")
    # the description is kept for the analyst and the audit trail, not shown
    assert v["technical"] == "reads as a Warranty and Policy Terms"
    assert v["reads_as"] == "warranty_terms"
    assert "warranty" not in v["detail"].lower()

    Reading.is_document = False
    v = document_engine.misfiling_from_reading("product_listing", Reading())
    assert v["detail"] == ("This is not the product listing we asked for. "
                           "Please upload the correct file.")
    assert "photograph" not in v["detail"].lower()


def test_the_portal_gate_sees_rejections(conn):
    """The endpoint must hand `collect` rows in the shape `rejection` reads.

    It set r["ai"] only, while evidence_engine.rejection reads r["ai_analysis"],
    so the gate this endpoint called saw no rejections at all: every file
    counted however wrong, and the stale verdicts surfaced against items the
    panel had already declared received.
    """
    from app import db
    from app.engines import evidence_engine

    bad = {"item": "return_policy", "acquired_at": "2026-08-25T09:00:00Z",
           "ai_analysis_json": db.jdumps({"document": {
               "doc_type": "warranty_terms", "char_count": 300,
               "misfiled": {"problem": "wrong_document", "detail": "not it"}}})}
    prepared = dict(bad)
    prepared["ai"] = prepared["ai_analysis"] = db.jloads(bad["ai_analysis_json"])
    assert evidence_engine.rejection(prepared) is not None

    only_ai = dict(bad)
    only_ai["ai"] = db.jloads(bad["ai_analysis_json"])
    assert evidence_engine.rejection(only_ai) is None, \
        "documents the shape mismatch this test exists to prevent"
