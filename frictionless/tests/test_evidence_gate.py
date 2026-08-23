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

    # Both windows are now long past: 24 hours for the card member, and more
    # than the merchant's window however the rulebook set it.
    conn.execute("UPDATE disputes SET filed_at=? WHERE id=?",
                 ("2026-01-01T09:00:00Z", filed["id"]))
    conn.commit()

    dispute = db.q1(conn, "SELECT * FROM disputes WHERE id=?", (filed["id"],))
    state = intake.readiness(conn, dispute)
    assert state["may_assess"], "expired windows must release the case"
    assert "deadline passed" in state["reason"]
    for party in state["parties"].values():
        assert party["deadline"]["expired"]


def test_sweep_moves_expired_cases_without_anyone_asking(client, conn):
    from app import db
    from app.services import intake

    tok = _login(client, "sara@example.com")
    filed, _ = _file_dispute(client, tok)
    conn.execute("UPDATE disputes SET filed_at=? WHERE id=?",
                 ("2026-01-01T09:00:00Z", filed["id"]))
    conn.commit()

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
