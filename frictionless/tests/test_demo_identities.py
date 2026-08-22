"""Multi-party demo identities: every curated scenario has a login for its
card member and its merchant; several identities own more than one dispute;
role scoping still holds for the new accounts."""
from fastapi.testclient import TestClient

from app.main import app
from app.services import auth
from app.services.auth import DEMO_PASSWORD

M = {a["email"]: a for a in auth.DEMO_ACCOUNTS}


def _login(client, email, password=DEMO_PASSWORD):
    return client.post("/api/auth/login", json={"email": email, "password": password})


def test_every_account_logs_in_with_the_demo_password(client):
    for acc in auth.DEMO_ACCOUNTS:
        r = _login(client, acc["email"])
        assert r.status_code == 200, acc["email"]
        assert r.json()["user"]["role"] == acc["role"]
        assert r.json()["user"]["display_name"] == acc["display_name"]
    assert _login(client, "rahul@example.com", "wrong").status_code == 401


def test_every_curated_scenario_has_member_and_merchant_accounts(client):
    cases = client.get("/api/demo/cases").json()["cases"]   # query fallback -> analyst
    assert len(cases) == 8, "the 8 curated scenarios stay the primary demo set"
    for c in cases:
        cm = next((a for a in auth.DEMO_ACCOUNTS
                   if a["card_member_id"] and c["customer_name"] == a["display_name"]), None)
        mm = next((a for a in auth.DEMO_ACCOUNTS
                   if a["merchant_id"] and c["merchant_name"] == a["display_name"]), None)
        assert cm, f"no card member account for {c['customer_name']}"
        assert mm, f"no merchant account for {c['merchant_name']}"


def _scoped(client, email):
    tok = _login(client, email).json()["token"]
    return client.get("/api/cases", headers={"Authorization": f"Bearer {tok}"}).json()["cases"]


def test_multi_dispute_card_members(client):
    counts = {}
    all_cases = client.get("/api/cases").json()["cases"]
    for c in all_cases:
        counts[c["card_member_id"]] = counts.get(c["card_member_id"], 0) + 1
    multi = [k for k, v in counts.items() if v >= 2]
    assert len(multi) >= 3, f"expected >=3 card members with 2+ disputes, got {multi}"
    # and the logins actually see all of their own disputes
    assert len(_scoped(client, "rahul@example.com")) == counts["CM-1001"] >= 2
    assert len(_scoped(client, "arjun@example.com")) == counts["CM-1002"] >= 2
    assert len(_scoped(client, "sara@example.com")) == counts["CM-1006"] >= 2


def test_multi_dispute_merchants(client):
    counts = {}
    for c in client.get("/api/cases").json()["cases"]:
        counts[c["merchant_id"]] = counts.get(c["merchant_id"], 0) + 1
    multi = [k for k, v in counts.items() if v >= 2]
    assert len(multi) >= 2, f"expected >=2 merchants with 2+ disputes, got {multi}"
    assert len(_scoped(client, "electromart@example.com")) == counts["M-2001"] >= 2
    assert len(_scoped(client, "urbankart@example.com")) == counts["M-2002"] >= 2


def test_scoping_between_new_identities(client):
    rahul = _scoped(client, "rahul@example.com")
    sara_tok = _login(client, "sara@example.com").json()["token"]
    # Sara must not open Rahul's dispute even though both involve ElectroMart
    r = client.get(f"/api/cases/{rahul[0]['id']}", headers={"Authorization": f"Bearer {sara_tok}"})
    assert r.status_code == 404
    # ElectroMart sees both Rahul's and Sara's disputes (it is the merchant on both)
    em = _scoped(client, "electromart@example.com")
    names = {c["customer_name"] for c in em}
    assert "Rahul Sharma" in names and "Sara Fernandes" in names
    # ...with readable names and masked cards (existing PII policy)
    assert all(c["card_last4"] and "•" not in c["customer_name"] for c in em)
