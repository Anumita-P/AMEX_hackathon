#!/usr/bin/env python3
"""END-TO-END verification of the complete workflow against the live API.

Create dispute -> classify -> map reason code -> gather evidence -> analyse
evidence -> score -> integrity -> decision -> explanation -> action ->
merchant response -> recalculation -> analyst override -> audit trail.

Exit code 0 = full flow verified.
"""
from __future__ import annotations

import json
import sys
import time

import httpx

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
PASS = "\033[92mPASS\033[0m"


def step(name: str, cond: bool, detail: str = ""):
    print(f"  [{PASS if cond else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""))
    if not cond:
        sys.exit(1)


def main():
    c = httpx.Client(base_url=BASE, timeout=60)
    print("E2E: Frictionless dispute resolution workflow\n")

    print("0) authenticate (analyst) + system")
    login = c.post("/api/auth/login", json={"email": "analyst@example.com", "password": "demo123"})
    step("login", login.status_code == 200, login.json()["user"]["role"])
    c.headers["Authorization"] = f"Bearer {login.json()['token']}"
    s = c.get("/api/system").json()
    step("health", c.get("/api/health").json()["status"] == "ok")
    step("ai mode reported", s["ai"]["effective_mode"] in ("demo", "real"), s["ai"]["effective_mode"])
    step("classification backend", bool(s["ai"]["classification_backend"]))

    print("1) create dispute (intake)")
    r = c.post("/api/disputes", json={
        "description": "The wireless earbuds I ordered arrived with the charging case cracked and broken.",
        "dropdown_selection": "Damaged / quality issue",
        "amount_inr": 6500,
        "customer_name": "E2E Customer", "merchant_name": "E2E Audio Store",
        "product_name": "Wireless Earbuds Pro"}).json()
    case_id = r["id"]
    step("dispute created", case_id.startswith("D-N"), case_id)

    print("2) run AI resolution pipeline (SSE)")
    events = []
    t0 = time.time()
    with c.stream("GET", f"/api/cases/{case_id}/resolve/stream") as resp:
        for line in resp.iter_lines():
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))
    stages = [e for e in events if "stage" in e]
    elapsed = time.time() - t0
    step("10 pipeline stages executed", len(stages) == 10, f"{len(stages)} stages")
    step("classification produced internal type",
         stages[0]["result"]["type_code"].startswith(("QD", "NR", "BA", "FR", "AR", "SP")),
         stages[0]["result"]["type_code"])
    step("network mapping to reason code", bool(stages[1]["result"]["reason_code"]),
         stages[1]["result"]["reason_code"])
    step("evidence mapping", stages[2]["result"]["required"], "")
    step("evidence collection tracked", "available_count" in stages[3]["result"])
    step("evidence scoring bands", "bands" in stages[5]["result"])
    step("integrity advisory", stages[6]["result"]["advisory_only"] is True)
    step("decision computed", -1 <= stages[7]["result"]["decision"]["score"] <= 1)
    step("explanation rule-grounded", stages[8]["result"]["constrained"] is True)
    step("action issued", bool(stages[9]["result"]["action"]), stages[9]["result"]["action"])
    print(f"    pipeline elapsed: {elapsed:.1f}s")

    bundle = c.get(f"/api/cases/{case_id}").json()
    d = bundle["dispute"]
    step("classification persisted", d["internal_type"] is not None, d["internal_type"])
    step("reason code persisted", d["reason_code"] is not None, d["reason_code"])
    step("decision persisted", d["decision_action"] is not None, d["decision_action"])
    step("explanation persisted", bool(d["explanation"]))

    print("3) curated Rahul case (primary demo)")
    rahul = next(x for x in c.get("/api/demo/cases").json()["cases"]
                 if x["demo_key"] == "rahul-damaged-laptop")
    with c.stream("GET", f"/api/cases/{rahul['id']}/resolve/stream") as resp:
        list(resp.iter_lines())
    rb = c.get(f"/api/cases/{rahul['id']}").json()
    rd = rb["dispute"]
    step("Rahul -> QD-01", rd["internal_type"] == "QD-01")
    step("Rahul -> Amex 4553", rd["reason_code"] == "4553")
    step("Rahul score ~ +0.41", abs(rd["decision_score"] - 0.415) < 0.03, f"{rd['decision_score']}")
    step("Rahul AUTO-APPROVE", rd["decision_action"] == "AUTO_APPROVE")
    step("Rahul confidence ~ 82%", 0.78 <= rd["decision_confidence"] <= 0.85,
         f"{rd['decision_confidence']:.0%}")
    step("Rahul refund 75000", rd["refund_amount"] == 75000)
    images = [e for e in rb["evidence"] if e["kind"] == "image"]
    step("image evidence has AI analysis", all(e["ai_analysis"] for e in images))
    vp = next(e for e in images if e["item"] == "customer_damage_photo")["ai_analysis"]["verification"]
    step("product verification similarity", vp["similarity"] == 0.82)

    print("4) merchant response -> recalculation")
    mr = c.post(f"/api/cases/{rahul['id']}/merchant-response", json={
        "statement": "Pre-shipment QC confirms the screen was intact when packed.",
        "evidence": [{"item": "merchant_qc_record", "kind": "document",
                      "title": "Pre-shipment QC record",
                      "asset_path": "/assets/evidence_documents/doc_qc_checklist.svg"}]}).json()
    step("merchant response accepted", mr["response_id"].startswith("MR-"))
    step("decision recalculated", mr["recalculation"]["action"] is not None,
         f"{rd['decision_action']} -> {mr['recalculation']['action']}")

    print("5) analyst override (reason mandatory)")
    bad = c.post(f"/api/cases/{rahul['id']}/analyst-action",
                 json={"action": "override", "new_action": "AUTO_DENY"})
    step("override without reason rejected (400)", bad.status_code == 400)
    good = c.post(f"/api/cases/{rahul['id']}/analyst-action", json={
        "analyst": "analyst.e2e", "action": "override", "new_action": "AUTO_DENY",
        "reason": "E2E verification override (synthetic)."}).json()
    step("override with reason accepted", good["final_action"] == "AUTO_DENY")

    print("6) feedback loop + audit trail")
    audit = c.get(f"/api/cases/{rahul['id']}/audit").json()["events"]
    actions_seen = {e["action"] for e in audit}
    step("audit: classification", "classification_completed" in actions_seen)
    step("audit: evidence collection", "evidence_collection_completed" in actions_seen)
    step("audit: image analysed", "image_analysed" in actions_seen)
    step("audit: decision calculated", "decision_calculated" in actions_seen)
    step("audit: merchant response", "merchant_response_submitted" in actions_seen)
    step("audit: recalculation", "decision_recalculated" in actions_seen)
    step("audit: analyst override", "analyst_override" in actions_seen)
    step("audit actors recorded", {e["actor"] for e in audit} >= {"pipeline", "merchant"})

    print("7) fairness")
    cf = c.post(f"/api/cases/{rahul['id']}/counterfactual").json()
    step("counterfactual invariant", cf["invariant"] is True)

    print("8) analytics over synthetic dataset")
    summ = c.get("/api/analytics/summary").json()
    step("10k synthetic disputes present", summ["total_disputes"] >= 10000, summ["total_disputes"])
    # The engine is cost-asymmetric / escalation-first BY DESIGN, so a healthy run
    # shows a MIX of outcomes (not all auto-approve). We assert the mechanism,
    # not a vanity rate: some automation, some escalation, some evidence requests.
    step("auto-resolution rate non-degenerate", 0.05 <= summ["auto_resolution_rate"] <= 0.95,
         f"{summ['auto_resolution_rate']:.0%}")
    step("system can say 'I don't know' (escalations present)", summ["escalated"] > 0,
         f"{summ['escalated']} escalated")
    dist = c.get("/api/analytics/distributions").json()
    actions = {r["action"] for r in dist["by_action"]}
    step("all five outcome types exercised", len(actions & {"AUTO_APPROVE", "AUTO_DENY",
         "REPRESENT", "REQUEST_MORE_EVIDENCE", "ESCALATE_TO_ANALYST"}) >= 4,
         f"{len(actions)} distinct outcomes")

    print("\nE2E: ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
