"""Prometheus metrics.

Two things are asserted, and neither is "the numbers are right":

  * The endpoint works and degrades honestly when `prometheus-client` is absent
    - metrics are optional like every other capability here.
  * CARDINALITY is bounded. Labelling a series with a dispute id would work
    perfectly in a test and quietly destroy a Prometheus server in production,
    so the label sets are pinned explicitly.
"""
from __future__ import annotations

import re

import pytest
from fastapi.testclient import TestClient

from app import config, db
from app.main import app
from app.observability import metrics


@pytest.fixture(scope="module")
def client(db_path):
    config.DB_PATH = __import__("pathlib").Path(db_path)
    with TestClient(app) as c:
        yield c


def test_metrics_endpoint_serves_prometheus_text(client):
    r = client.get("/metrics")
    assert r.status_code == 200
    assert "text/plain" in r.headers["content-type"]


def test_endpoint_degrades_honestly_without_the_dependency(monkeypatch):
    """No prometheus-client must mean an explanation, not a 500."""
    monkeypatch.setattr(metrics, "METRICS_AVAILABLE", False)
    body, content_type = metrics.render_latest()
    text = body.decode()
    assert "not installed" in text
    assert "pip install prometheus-client" in text
    assert "text/plain" in content_type


def test_recorders_are_no_ops_when_unavailable(monkeypatch):
    """Every recorder is called from the hot path; none may raise."""
    monkeypatch.setattr(metrics, "METRICS_AVAILABLE", False)
    metrics.record_stage("classification", 12.5)
    metrics.record_decision({"action": "AUTO_APPROVE", "score": 0.4}, {}, {})
    metrics.record_image_analysis({"verification": {}, "damage": {}})
    metrics.record_evidence({"weighted_completeness": 0.8}, [{"band": "STRONG"}])
    metrics.record_retrieval(True, 0.01, 3)
    metrics.record_pipeline_run("demo", "AUTO_APPROVE", 1.0)
    metrics.set_backend_state("torch", True)
    with metrics.track_request("GET", "/x") as set_status:
        set_status(200)


def test_recorders_tolerate_malformed_input():
    """Metrics must never be the reason a decision fails to record."""
    metrics.record_decision({"action": "X", "score": None, "confidence": "bad"}, None, None)
    metrics.record_image_analysis({"damage": {"provenance": None}})
    metrics.record_evidence(None, None)
    metrics.record_stage("s", None)


@pytest.mark.skipif(not metrics.METRICS_AVAILABLE, reason="prometheus-client not installed")
def test_pipeline_run_populates_decision_and_grounding_series(client, conn):
    """The series the dashboard depends on must actually appear after a run."""
    from app.services import pipeline

    case_id = conn.execute(
        "SELECT id FROM disputes WHERE case_no IS NOT NULL LIMIT 1").fetchone()[0]
    pipeline.run_pipeline_sync(conn, case_id)

    text = client.get("/metrics").text
    for series in ("frictionless_decisions_total",
                   "frictionless_stage_b_assessments_total",
                   "frictionless_pipeline_stage_duration_seconds",
                   "frictionless_evidence_items_total",
                   "frictionless_backend_available"):
        assert series in text, f"missing {series}"


@pytest.mark.skipif(not metrics.METRICS_AVAILABLE, reason="prometheus-client not installed")
def test_grounding_provenance_is_a_label(client):
    """The whole point of the capability dashboard: a deployment that loses its
    weights must be visible as a label change, not only in the UI."""
    text = client.get("/metrics").text
    assert "frictionless_stage_b_assessments_total" in text
    assert "provenance=" in text


@pytest.mark.skipif(not metrics.METRICS_AVAILABLE, reason="prometheus-client not installed")
def test_no_unbounded_labels(client):
    """Case ids, dispute ids and raw paths must never become label values.

    This is the failure that looks fine locally and takes down a Prometheus
    server once real traffic arrives.
    """
    text = client.get("/metrics").text
    for line in text.splitlines():
        if not line.startswith("frictionless_") or "{" not in line:
            continue
        labels = line[line.index("{") + 1:line.rindex("}")]

        # No label VALUE may be a generated id (D-5b17af49 / DS-007650 / DEC-...).
        assert not re.search(r'"[^"]*\b(D|DS|DEC|RFD|EV|EVS)-[0-9a-f]{4,}', labels), line

        # No label KEY may be an identity field. Note this checks keys, not the
        # whole string: `endpoint="/api/cases/{case_id}"` is the ROUTE TEMPLATE
        # and is exactly what we want - the placeholder is the fix, not the bug.
        keys = set(re.findall(r'(\w+)=', labels))
        assert not (keys & {"case_id", "dispute_id", "evidence_id", "id"}), line


@pytest.mark.skipif(not metrics.METRICS_AVAILABLE, reason="prometheus-client not installed")
def test_http_endpoint_label_uses_route_template(client):
    """`/api/cases/{case_id}`, never `/api/cases/D-5b17af49`."""
    conn = db.connect()
    row = db.q1(conn, "SELECT id FROM disputes WHERE case_no IS NOT NULL LIMIT 1")
    client.get(f"/api/cases/{row['id']}")

    text = client.get("/metrics").text
    endpoints = re.findall(r'endpoint="([^"]+)"', text)
    concrete = [e for e in endpoints if re.search(r"/D-[0-9a-f]{4,}", e)]
    assert not concrete, f"raw ids leaked into endpoint labels: {concrete[:3]}"


def test_metrics_info_reports_state():
    info = metrics.metrics_info()
    assert info["endpoint"] == "/metrics"
    assert isinstance(info["available"], bool)
    assert info["namespace"] == "frictionless"
