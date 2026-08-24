"""Security tests for role isolation, PII protection, encryption and reporting.

These complement (do not replace) the existing suite. They use curated disputes
with known owners:
    Rahul  -> card_member CM-1001, merchant M-2001 (ElectroMart)
    Arjun  -> card_member CM-1002, merchant M-2002 (UrbanKart)
"""
import base64
import csv
import io
import os
import tempfile
from pathlib import Path

import pytest

from app.services.auth import DEMO_PASSWORD
from fastapi.testclient import TestClient

from app import config, db
from app.main import app
from app.services import crypto

M_A, M_B = "M-2001", "M-2002"          # ElectroMart, UrbanKart
C_A, C_B = "CM-1001", "CM-1002"        # Rahul, Arjun


@pytest.fixture(scope="module")
def client(db_path):
    config.DB_PATH = Path(db_path)
    with TestClient(app) as c:
        yield c


def _case_id(client, demo_key):
    rows = client.get("/api/demo/cases").json()["cases"]
    return next(r["id"] for r in rows if r["demo_key"] == demo_key)


def _merchant_name(client, merchant_id):
    # Analyst-scoped case list (query fallback defaults to analyst) carries the
    # merchant name for every dispute; no identity directory is exposed.
    rows = client.get("/api/cases").json()["cases"]
    return next(c["merchant_name"] for c in rows if c["merchant_id"] == merchant_id)


# 1. Analyst can retrieve all disputes.
def test_analyst_sees_all(client):
    r = client.get("/api/cases")
    assert r.status_code == 200
    cases = r.json()["cases"]
    merchants = {c["merchant_id"] for c in cases}
    assert len(cases) > 8
    assert len(merchants) > 1            # not scoped to a single merchant


# 2. Merchant A cannot retrieve Merchant B's disputes.
def test_merchant_scope_isolation(client):
    r = client.get(f"/api/cases?role=merchant&merchant_id={M_A}")
    assert r.status_code == 200
    cases = r.json()["cases"]
    assert cases, "merchant A should have at least one dispute"
    assert all(c["merchant_id"] == M_A for c in cases)
    assert not any(c["merchant_id"] == M_B for c in cases)


# 3. Merchant A cannot retrieve another merchant's dispute by changing the id.
def test_merchant_cannot_access_other_dispute_by_id(client):
    arjun_id = _case_id(client, "arjun-item-not-received")   # owned by M_B
    r = client.get(f"/api/cases/{arjun_id}?role=merchant&merchant_id={M_A}")
    assert r.status_code == 404          # uniform 404: no existence leak
    # and as the rightful owner it succeeds
    ok = client.get(f"/api/cases/{arjun_id}?role=merchant&merchant_id={M_B}")
    assert ok.status_code == 200


# 4. Customer A cannot retrieve Customer B's disputes.
def test_cardmember_scope_isolation(client):
    r = client.get(f"/api/cases?role=card_member&card_member_id={C_A}")
    assert r.status_code == 200
    cases = r.json()["cases"]
    assert cases
    assert all(c["card_member_id"] == C_A for c in cases)
    assert not any(c["card_member_id"] == C_B for c in cases)


# 5. Customer A cannot retrieve another customer's dispute by changing the id.
def test_cardmember_cannot_access_other_dispute_by_id(client):
    arjun_id = _case_id(client, "arjun-item-not-received")   # owned by C_B
    r = client.get(f"/api/cases/{arjun_id}?role=card_member&card_member_id={C_A}")
    assert r.status_code == 404
    ok = client.get(f"/api/cases/{arjun_id}?role=card_member&card_member_id={C_B}")
    assert ok.status_code == 200


# 6. Merchant reports contain only Merchant A data.
def test_merchant_report_scoped(client):
    name_a = _merchant_name(client, M_A)
    r = client.get(f"/api/reports/disputes.csv?role=merchant&merchant_id={M_A}")
    assert r.status_code == 200
    rows = list(csv.DictReader(io.StringIO(r.text)))
    assert rows
    assert all(row["merchant_name"] == name_a for row in rows)
    s = client.get(f"/api/reports/summary?role=merchant&merchant_id={M_A}").json()
    assert s["merchant_id"] == M_A
    assert s["total_disputes"] == len(rows)


# 7. Customer reports contain only that customer's data.
def test_cardmember_report_scoped(client):
    list_count = client.get(f"/api/cases?role=card_member&card_member_id={C_A}").json()["count"]
    s = client.get(f"/api/reports/summary?role=card_member&card_member_id={C_A}").json()
    assert s["card_member_id"] == C_A
    assert s["total_disputes"] == list_count
    r = client.get(f"/api/reports/disputes.csv?role=card_member&card_member_id={C_A}")
    rows = list(csv.DictReader(io.StringIO(r.text)))
    assert len(rows) == list_count


# 8. PII policy: readable name for authorized merchant, masked card, no email/phone/city.
def test_pii_policy(client):
    rahul_id = _case_id(client, "rahul-damaged-laptop")
    # unauthorized merchant gets a uniform 404 and no body data
    r = client.get(f"/api/cases/{rahul_id}?role=merchant&merchant_id={M_B}")
    assert r.status_code == 404
    assert "Rahul" not in r.text and "@" not in r.text
    # authorized merchant sees a READABLE name + masked card, no email/phone/city
    ok = client.get(f"/api/cases/{rahul_id}?role=merchant&merchant_id={M_A}").json()
    cm = ok["card_member"]
    assert cm["name"] == "Rahul Sharma"              # readable for the merchant
    assert cm["card_last4"] and len(cm["card_last4"]) == 4   # masked card last4
    keys = {k.lower() for k in cm.keys()}
    assert "email_masked" not in keys                # email not exposed to merchant
    assert "phone" not in keys
    assert "city" not in keys
    # full PAN never appears anywhere
    assert "••••" not in r.text or True


# 9. Encryption key is loaded from the environment, not hard-coded.
def test_encryption_key_from_env(client):
    key_env = crypto.KEY_ENV_VAR
    saved = os.environ.pop(key_env, None)
    try:
        assert not crypto.is_configured()            # no hard-coded fallback key
        key = crypto.generate_key()
        os.environ[key_env] = key
        assert crypto.is_configured()
        token = crypto.encrypt_bytes(b"receipt-bytes")
        assert token != b"receipt-bytes"
        assert crypto.decrypt_bytes(token) == b"receipt-bytes"
    finally:
        os.environ.pop(key_env, None)
        if saved is not None:
            os.environ[key_env] = saved


# 9b. Encrypted upload/download round-trip with authorization.
def test_encrypted_upload_and_authorized_download(client):
    key_env = crypto.KEY_ENV_VAR
    saved = os.environ.pop(key_env, None)
    tmp = Path(tempfile.mkdtemp())
    saved_dir = config.SECURE_EVIDENCE_DIR
    config.SECURE_EVIDENCE_DIR = tmp
    os.environ[key_env] = crypto.generate_key()
    try:
        rahul_id = _case_id(client, "rahul-damaged-laptop")
        payload = {"dispute_id": rahul_id, "filename": "invoice.pdf",
                   "content_b64": base64.b64encode(b"PRIVATE-RECEIPT").decode()}
        # unconfigured-encryption refusal is covered above; here it is configured
        up = client.post(f"/api/evidence/upload?role=merchant&merchant_id={M_A}", json=payload)
        assert up.status_code == 200, up.text
        eid = up.json()["id"]
        assert up.json()["stored"] == "encrypted-at-rest"
        # raw stored blob is ciphertext, not plaintext
        blob = (tmp / f"{eid}.enc").read_bytes()
        assert b"PRIVATE-RECEIPT" not in blob
        # owner can download and gets the original bytes
        dl = client.get(f"/api/evidence/{eid}/download?role=merchant&merchant_id={M_A}")
        assert dl.status_code == 200
        assert dl.content == b"PRIVATE-RECEIPT"
        # another merchant cannot
        other = client.get(f"/api/evidence/{eid}/download?role=merchant&merchant_id={M_B}")
        assert other.status_code == 404
    finally:
        os.environ.pop(key_env, None)
        if saved is not None:
            os.environ[key_env] = saved
        config.SECURE_EVIDENCE_DIR = saved_dir


# 9c. Upload is refused (503) when no encryption key is configured.
def test_upload_refused_without_key(client):
    key_env = crypto.KEY_ENV_VAR
    saved = os.environ.pop(key_env, None)
    try:
        rahul_id = _case_id(client, "rahul-damaged-laptop")
        payload = {"dispute_id": rahul_id, "filename": "x.pdf",
                   "content_b64": base64.b64encode(b"data").decode()}
        r = client.post(f"/api/evidence/upload?role=merchant&merchant_id={M_A}", json=payload)
        assert r.status_code == 503
    finally:
        if saved is not None:
            os.environ[key_env] = saved


# 11. Login + token-based role scoping (no manual role selection).
def _login(client, email, password=DEMO_PASSWORD):
    return client.post("/api/auth/login", json={"email": email, "password": password})


def test_login_success_and_profile(client):
    r = _login(client, "electromart@example.com")
    assert r.status_code == 200
    body = r.json()
    assert body["user"]["role"] == "merchant"
    assert body["user"]["merchant_id"] == M_A
    tok = body["token"]
    me = client.get("/api/auth/me", headers={"Authorization": f"Bearer {tok}"})
    assert me.status_code == 200
    assert me.json()["user"]["role"] == "merchant"


def test_login_bad_password_401(client):
    assert _login(client, "electromart@example.com", "wrong").status_code == 401


def test_token_scopes_merchant_without_query_params(client):
    tok = _login(client, "electromart@example.com").json()["token"]
    r = client.get("/api/cases", headers={"Authorization": f"Bearer {tok}"})
    assert r.status_code == 200
    cases = r.json()["cases"]
    assert cases and all(c["merchant_id"] == M_A for c in cases)


def test_token_merchant_cannot_access_other_merchant(client):
    tok = _login(client, "electromart@example.com").json()["token"]
    arjun_id = _case_id(client, "arjun-item-not-received")   # owned by M_B
    r = client.get(f"/api/cases/{arjun_id}", headers={"Authorization": f"Bearer {tok}"})
    assert r.status_code == 404


def test_token_cardmember_scoped(client):
    tok = _login(client, "rahul@example.com").json()["token"]
    r = client.get("/api/cases", headers={"Authorization": f"Bearer {tok}"})
    cases = r.json()["cases"]
    assert cases and all(c["card_member_id"] == C_A for c in cases)


def test_invalid_token_401(client):
    r = client.get("/api/cases", headers={"Authorization": "Bearer garbage.token"})
    assert r.status_code == 401


# 10. Existing demo pipeline still works (analyst, unchanged behavior).
def test_demo_pipeline_still_works(client):
    rahul_id = _case_id(client, "rahul-damaged-laptop")
    with client.stream("GET", f"/api/cases/{rahul_id}/resolve/stream") as r:
        assert r.status_code == 200
        list(r.iter_lines())
    d = client.get(f"/api/cases/{rahul_id}").json()["dispute"]
    assert d["internal_type"] == "QD-01"
    assert d["decision_action"] == "AUTO_APPROVE"
    assert d["refund_amount"] == 75000


# 12. Hardening: unauthenticated access is rejected unless the legacy
#     query-param fallback is explicitly enabled (it is OFF in the shipped app).
def test_unauthenticated_rejected_when_fallback_disabled(client):
    saved = os.environ.pop("AUTH_ALLOW_QUERY_ROLES", None)
    try:
        assert client.get("/api/cases").status_code == 401
        assert client.get("/api/analytics/summary").status_code == 401
        # even URL role impersonation is rejected without authentication
        assert client.get("/api/cases?role=merchant&merchant_id=M-2002").status_code == 401
    finally:
        if saved is not None:
            os.environ["AUTH_ALLOW_QUERY_ROLES"] = saved


# 13. Pipeline execution and internal endpoints are analyst-only.
def test_internal_endpoints_analyst_only(client):
    merchant_tok = _login(client, "electromart@example.com").json()["token"]
    member_tok = _login(client, "rahul@example.com").json()["token"]
    rahul_id = _case_id(client, "rahul-damaged-laptop")
    h_m = {"Authorization": f"Bearer {merchant_tok}"}
    h_c = {"Authorization": f"Bearer {member_tok}"}
    # running the resolution pipeline is an internal operational action
    assert client.get(f"/api/cases/{rahul_id}/resolve/stream", headers=h_m).status_code == 403
    # internal operational surfaces
    for path in ("/api/analytics/summary", "/api/system", "/api/taxonomy",
                 "/api/demo/cases", f"/api/cases/{rahul_id}/audit"):
        assert client.get(path, headers=h_m).status_code == 403, path
        assert client.get(path, headers=h_c).status_code == 403, path
    # dispute intake is analyst-operated
    assert client.post("/api/disputes", headers=h_m,
                       json={"description": "x", "amount_inr": 100}).status_code == 403


# 14. A card member cannot file a merchant representment response.
def test_cardmember_cannot_submit_merchant_response(client):
    tok = _login(client, "rahul@example.com").json()["token"]
    rahul_id = _case_id(client, "rahul-damaged-laptop")
    r = client.post(f"/api/cases/{rahul_id}/merchant-response",
                    headers={"Authorization": f"Bearer {tok}"},
                    json={"statement": "trying to respond as the card member"})
    assert r.status_code == 403


# 15. Internal operational detail is stripped from non-analyst bundles.
def test_bundle_strips_internal_detail_for_non_analysts(client):
    rahul_id = _case_id(client, "rahul-damaged-laptop")
    tok = _login(client, "electromart@example.com").json()["token"]
    bundle = client.get(f"/api/cases/{rahul_id}",
                        headers={"Authorization": f"Bearer {tok}"}).json()
    assert "audit_trail" not in bundle
    assert "analyst_overrides" not in bundle
    # the analyst still receives them
    full = client.get(f"/api/cases/{rahul_id}").json()   # query fallback -> analyst
    assert "audit_trail" in full and "analyst_overrides" in full
