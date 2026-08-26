import pytest
from fastapi.testclient import TestClient

from app import config, db
from app.main import app


@pytest.fixture(scope="module")
def client(db_path):
    config.DB_PATH = __import__("pathlib").Path(db_path)
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    assert r.json()["synthetic_data"] is True


def test_system_reports_ai_mode(client):
    r = client.get("/api/system")
    assert r.status_code == 200
    body = r.json()
    assert body["ai"]["effective_mode"] in ("demo", "real")
    assert "gpu" in body["ai"]


def test_list_cases(client):
    r = client.get("/api/cases")
    assert r.status_code == 200
    assert r.json()["count"] > 0


def test_demo_cases(client):
    r = client.get("/api/demo/cases")
    body = r.json()
    assert r.status_code == 200
    assert body["count"] == 8
    keys = {c["demo_key"] for c in body["cases"]}
    assert "rahul-damaged-laptop" in keys


def test_case_bundle(client):
    demo = client.get("/api/demo/cases").json()["cases"][0]
    r = client.get(f"/api/cases/{demo['id']}")
    assert r.status_code == 200
    body = r.json()
    assert body["dispute"]["case_no"]
    assert body["card_member"]["name"]
    assert isinstance(body["evidence"], list)


def test_analytics(client):
    s = client.get("/api/analytics/summary").json()
    assert s["total_disputes"] > 300
    assert s["synthetic_data"] is True
    d = client.get("/api/analytics/distributions").json()
    assert len(d["by_action"]) >= 3


def test_taxonomy_endpoint(client):
    r = client.get("/api/taxonomy")
    assert r.status_code == 200
    assert len(r.json()["types"]) == 42   # 36 + the CR family from the supplied workbook


def test_evidence_detail(client):
    demo = client.get("/api/demo/cases").json()["cases"][0]
    bundle = client.get(f"/api/cases/{demo['id']}").json()
    ev_id = bundle["evidence"][0]["id"]
    r = client.get(f"/api/evidence/{ev_id}")
    assert r.status_code == 200
    assert r.json()["title"]


def test_pipeline_stream_and_decision(client):
    demo = next(c for c in client.get("/api/demo/cases").json()["cases"]
                if c["demo_key"] == "rahul-damaged-laptop")
    events = []
    with client.stream("GET", f"/api/cases/{demo['id']}/resolve/stream") as r:
        assert r.status_code == 200
        for line in r.iter_lines():
            if line.startswith("data: "):
                events.append(line[6:])
    assert len(events) >= 11
    bundle = client.get(f"/api/cases/{demo['id']}").json()
    d = bundle["dispute"]
    assert d["internal_type"] == "QD-01"
    assert d["decision_action"] == "AUTO_APPROVE"
    assert d["refund_amount"] == 75000
    assert d["reason_code"] == "4553"
    assert len(bundle["audit_trail"]) >= 10


def test_merchant_response_recalculates(client):
    demo = next(c for c in client.get("/api/demo/cases").json()["cases"]
                if c["demo_key"] == "aditi-service-not-provided")
    r = client.post(f"/api/cases/{demo['id']}/merchant-response", json={
        "statement": "We located the call recording: the guest rescheduled and the stay was rebooked.",
        "evidence": [{"item": "checkin_record", "kind": "structured",
                      "title": "Rebooked stay check-in record",
                      "data": {"checked_in": False, "rebooked": True}}],
    })
    assert r.status_code == 200
    body = r.json()
    assert body["recalculation"]["action"]
    bundle = client.get(f"/api/cases/{demo['id']}").json()
    assert len(bundle["merchant_responses"]) >= 1


def test_analyst_override_requires_reason(client):
    # Rahul was resolved to AUTO_APPROVE by the pipeline test above
    demo = next(c for c in client.get("/api/demo/cases").json()["cases"]
                if c["demo_key"] == "rahul-damaged-laptop")
    r = client.post(f"/api/cases/{demo['id']}/analyst-action", json={
        "analyst": "analyst.demo", "action": "override", "new_action": "AUTO_DENY"})
    assert r.status_code == 400
    r2 = client.post(f"/api/cases/{demo['id']}/analyst-action", json={
        "analyst": "analyst.demo", "action": "override", "new_action": "AUTO_DENY",
        "reason": "E2E verification override (synthetic)."})
    assert r2.status_code == 200
    assert r2.json()["original_action"] == "AUTO_APPROVE"
    assert r2.json()["final_action"] == "AUTO_DENY"
    audit = client.get(f"/api/cases/{demo['id']}/audit").json()["events"]
    assert any("override" in e["action"] for e in audit)


def test_override_without_ai_decision_conflicts(client):
    # Rohan never went through the pipeline in this suite -> no AI recommendation yet
    demo = next(c for c in client.get("/api/demo/cases").json()["cases"]
                if c["demo_key"] == "rohan-ambiguous-case")
    r = client.post(f"/api/cases/{demo['id']}/analyst-action", json={
        "analyst": "analyst.demo", "action": "override", "new_action": "AUTO_APPROVE",
        "reason": "should conflict"})
    assert r.status_code == 409


def test_feedback_loop_records_analyst_vs_ai(client):
    r = client.get("/api/feedback")
    assert r.status_code == 200
    body = r.json()
    assert body["total"] >= 1                    # override test above stored one
    rec = body["records"][0]
    assert rec["ai_action"] and rec["analyst_action"]
    assert "agreement" in rec


def test_distributions_include_completeness_and_integrity(client):
    d = client.get("/api/analytics/distributions").json()
    assert "completeness_hist" in d and len(d["completeness_hist"]) >= 5
    assert "integrity_suspicion_hist" in d
    assert sum(b["n"] for b in d["completeness_hist"]) > 0


def test_counterfactual_invariant(client):
    demo = next(c for c in client.get("/api/demo/cases").json()["cases"]
                if c["demo_key"] == "rahul-damaged-laptop")
    client.get(f"/api/cases/{demo['id']}/resolve/stream").read()
    r = client.post(f"/api/cases/{demo['id']}/counterfactual")
    assert r.status_code == 200
    assert r.json()["invariant"] is True


def test_mail_status_does_not_claim_it_can_send_without_credentials(monkeypatch):
    """"Configured" used to mean SMTP_HOST is set, which is not the same thing.

    Every message was written to the outbox and every send failed at AUTH,
    silently, because sending is best-effort on top of a record that already
    exists - so the interface reported smtp_configured: true while nothing had
    ever left the machine.
    """
    from app.services import mailer

    monkeypatch.setenv("SMTP_HOST", "sandbox.smtp.mailtrap.io")
    monkeypatch.setenv("SMTP_USER", "")
    monkeypatch.setenv("SMTP_PASSWORD", "")
    status = mailer.delivery_status()
    assert status["configured"] is True
    assert status["can_send"] is False
    assert "SMTP_USER" in status["reason"]
    assert mailer.is_configured() is False

    monkeypatch.setenv("SMTP_USER", "someuser")
    monkeypatch.setenv("SMTP_PASSWORD", "somepass")
    assert mailer.delivery_status()["can_send"] is True
    assert mailer.is_configured() is True


def test_no_smtp_host_at_all_is_reported_plainly(monkeypatch):
    from app.services import mailer

    monkeypatch.delenv("SMTP_HOST", raising=False)
    status = mailer.delivery_status()
    assert status == {"configured": False, "can_send": False,
                      "reason": status["reason"]}
    assert "outbox" in status["reason"]
