"""Derive, diff, promote - and the guardrails that keep it safe.

The design point being pinned: deriving requirements from the rulebook must
never write runtime config on its own. The evidence matrix decides whether a
dispute can auto-resolve, and the current extraction demonstrates exactly why
that matters - C32 (goods damaged or defective) yields ZERO merchant
requirements, because the PDF parser lost a section. Applied unreviewed, every
damage dispute would stop asking the merchant for anything and their burden
would be discharged by default, with a green test suite.
"""
import yaml

from app import config
from app.rules import code_translation as ct


# --------------------------------------------------------------------------
# Code translation
# --------------------------------------------------------------------------

def test_us_to_au_translation_round_trips():
    assert ct.au_for("C32") == "4553"
    assert ct.au_for("C08") == "4554"
    assert ct.au_for("P08") == "4512"
    assert "C31" in ct.us_for("4553") and "C32" in ct.us_for("4553")


def test_4553_splits_into_two_us_codes():
    """One AU code, two published reasons - the join is many-to-one."""
    assert ct.reason_label("C31").startswith("Reason 1")
    assert ct.reason_label("C32").startswith("Reason 2")
    assert ct.au_for("C31") == ct.au_for("C32") == "4553"


def test_unknown_code_returns_none_rather_than_guessing():
    assert ct.au_for("ZZ9") is None
    assert ct.us_for("9999") == []


def test_translation_agrees_with_the_documents_own_iso_codes():
    """The derivation reads an ISO code off the regulations beside each US code.

    That is an independent witness to the hand-written table, so disagreement
    means one of the two is wrong and neither may be trusted silently.
    """
    from app.rules.requirement_review import load_derived
    derived = load_derived()
    if not derived:
        import pytest
        pytest.skip("no derived matrix on this machine")
    report = ct.verify_against_derived(derived)
    assert report["consistent"], report["disagree"]
    assert not report["unknown"], report["unknown"]


def test_internal_types_are_recomputed_not_read_from_the_file():
    """The derived file's own `internal_types` were computed against the
    pre-correction mapping and are wrong for 11 of 14 codes.

    C08 is the clearest: the file says it covers NR-02 and SP-04; under the
    corrected mapping it covers all five NR types, QD-05 and four SP types.
    """
    fresh = ct.internal_types_for("4554")
    assert {"NR-01", "NR-02", "NR-03", "NR-04", "NR-05"} <= set(fresh)
    assert "QD-05" in fresh          # missing parts is partial receipt
    assert "SP-04" not in fresh      # below-standard service is 4553, not 4554


# --------------------------------------------------------------------------
# Review
# --------------------------------------------------------------------------

def test_review_is_a_pure_read(tmp_path):
    """Looking must not change the matrix."""
    from app.rules import requirement_review as rr
    before = config.CONFIG_DIR.joinpath("evidence_rules.yaml").read_bytes()
    rr.review(["QD-01"])
    after = config.CONFIG_DIR.joinpath("evidence_rules.yaml").read_bytes()
    assert before == after


def test_empty_party_lists_are_reported_as_parser_gaps():
    """An empty merchant list must never read as "the network asks nothing"."""
    from app.rules import requirement_review as rr
    derived = rr.load_derived()
    if not derived:
        import pytest
        pytest.skip("no derived matrix on this machine")
    warnings = rr._extraction_warnings(derived)
    c32 = [w for w in warnings
           if w["reason_code"] == "C32" and w["party"] == "merchant"]
    assert c32, "C32 has no merchant requirements and that must be flagged"
    assert "parser gap" in c32[0]["detail"]


def test_requirements_in_force_are_never_proposed_for_removal():
    """Absence from an incomplete extraction is not evidence of absence.

    QD-01 requires merchant_packaging_qc. C32's merchant list came back empty,
    so that item appears "unmentioned" - it is reported for a human to look at,
    and must not be presented as something to delete.
    """
    from app.rules import requirement_review as rr
    out = rr.review(["QD-01"])
    if not out.get("available"):
        import pytest
        pytest.skip("no derived matrix on this machine")
    block = out["types"][0]
    unmentioned = {x["item"] for x in block["in_force_not_in_rulebook"]}
    assert "merchant_packaging_qc" in unmentioned
    # Nothing in the payload proposes a removal.
    statuses = {r["status"] for r in block["rows"]}
    assert statuses <= {"would_add", "already_required", "unmatched"}


# --------------------------------------------------------------------------
# Promote
# --------------------------------------------------------------------------

def _matrix(path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def test_promote_writes_only_the_selected_rows(tmp_path):
    from app.rules import requirement_review as rr
    target = tmp_path / "evidence_rules.yaml"
    target.write_text(config.CONFIG_DIR.joinpath("evidence_rules.yaml")
                      .read_text(encoding="utf-8"), encoding="utf-8")

    before = _matrix(target)
    n_before = len(before["rules"]["QD-01"])

    out = rr.promote([{
        "internal_type": "QD-01", "item": "repair_replacement_attempt_proof",
        "party": "merchant", "kind": "document", "critical": False,
        "requirement": "Show that an attempt was made to repair or replace the goods",
        "citation": "Table 5-14 (p. 49)", "version_sha256": "abc123",
    }], actor="test-analyst", path=target)

    assert out["applied_count"] == 1
    after = _matrix(target)
    assert len(after["rules"]["QD-01"]) == n_before + 1
    added = [e for e in after["rules"]["QD-01"]
             if e["item"] == "repair_replacement_attempt_proof"][0]
    # The whole point: a promoted requirement can say why it exists.
    assert added["derived_from"] == "Table 5-14 (p. 49)"
    assert added["source_sha256"] == "abc123"
    assert added["promoted_by"] == "test-analyst"
    assert added["source"] == "merchant"
    # And nothing else moved.
    assert set(after["rules"]) == set(before["rules"])


def test_promote_is_idempotent(tmp_path):
    from app.rules import requirement_review as rr
    target = tmp_path / "evidence_rules.yaml"
    target.write_text(config.CONFIG_DIR.joinpath("evidence_rules.yaml")
                      .read_text(encoding="utf-8"), encoding="utf-8")
    sel = [{"internal_type": "QD-01", "item": "some_new_item",
            "party": "merchant", "citation": "Table 5-14"}]
    assert rr.promote(sel, path=target)["applied_count"] == 1
    second = rr.promote(sel, path=target)
    assert second["applied_count"] == 0 and second["skipped_count"] == 1
    assert second["skipped"][0]["why"] == "already required"


def test_promote_rejects_incomplete_rows(tmp_path):
    from app.rules import requirement_review as rr
    target = tmp_path / "evidence_rules.yaml"
    target.write_text(config.CONFIG_DIR.joinpath("evidence_rules.yaml")
                      .read_text(encoding="utf-8"), encoding="utf-8")
    out = rr.promote([{"internal_type": "", "item": "x"},
                      {"internal_type": "QD-01", "item": ""}], path=target)
    assert out["applied_count"] == 0 and out["skipped_count"] == 2


# --------------------------------------------------------------------------
# Access control - this changes what evidence a dispute requires
# --------------------------------------------------------------------------

def test_review_and_promote_reject_the_unauthenticated(client, monkeypatch):
    """As the app ships. The suite enables AUTH_ALLOW_QUERY_ROLES, a legacy
    identity fallback that is OFF by default, so it is disabled here - otherwise
    this would assert the test harness's behaviour rather than the product's."""
    monkeypatch.setenv("AUTH_ALLOW_QUERY_ROLES", "0")
    for path in ("/api/rules/review", "/api/rules/refresh", "/api/rules/promote"):
        r = client.get(path) if "review" in path else client.post(path, json={})
        assert r.status_code in (401, 403), f"{path} -> {r.status_code}"


def test_analyst_can_read_the_review(client):
    tok = client.post("/api/auth/login", json={
        "email": "analyst@example.com", "password": "Frictionless#2026"}).json()["token"]
    r = client.get("/api/rules/review?internal_type=QD-01",
                   headers={"Authorization": f"Bearer {tok}"})
    assert r.status_code == 200
    body = r.json()
    assert "types" in body and body.get("translation", {}).get("consistent") is True


def test_merchant_cannot_promote(client):
    tok = client.post("/api/auth/login", json={
        "email": "electromart@example.com",
        "password": "Frictionless#2026"}).json()["token"]
    r = client.post("/api/rules/promote",
                    headers={"Authorization": f"Bearer {tok}"},
                    json={"selections": [{"internal_type": "QD-01", "item": "x"}]})
    assert r.status_code in (401, 403)
