"""Capture REAL screenshots of the running Frictionless app for documentation.

Drives the live app (http://127.0.0.1:8000) through the REAL login form, one
session per demo account, and screenshots every major page/state.
Run AFTER the backend+frontend are running and the DB is built:

    python scripts/capture_screenshots.py

Screenshots are written to docs/figures/. No source logic is modified.
Note: running this script executes the AI pipeline on the Rahul demo case,
so rebuild the DB afterwards for a pristine demo state.
"""
import json
import os

from playwright.sync_api import sync_playwright

BASE = "http://127.0.0.1:8000"
OUT = "docs/figures"
os.makedirs(OUT, exist_ok=True)

ACCOUNTS = {
    "analyst": "analyst@example.com",
    "merchant": "electromart@example.com",
    "cardmember": "rahul@example.com",
}


def shot(page, name, full=False):
    page.screenshot(path=f"{OUT}/{name}.png", full_page=full)
    print("captured", name)


def login(ctx, email, password="demo123"):
    pg = ctx.new_page()
    pg.goto(BASE + "/login", wait_until="networkidle")
    pg.fill("#email", email)
    pg.fill("#password", password)
    pg.click("button[type=submit]")
    pg.wait_for_load_state("networkidle")
    pg.wait_for_timeout(600)
    return pg


def run():
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)

        # real demo case ids (needs an analyst session now)
        probe = browser.new_context()
        pg = login(probe, ACCOUNTS["analyst"])
        cases = json.loads(pg.request.get(f"{BASE}/api/demo/cases").text())["cases"]
        ids = {c["demo_key"]: c["id"] for c in cases}
        rahul = ids["rahul-damaged-laptop"]
        probe.close()

        # ---------------- Landing (signed out) ----------------
        c = browser.new_context(viewport={"width": 1440, "height": 900})
        pg = c.new_page()
        pg.goto(BASE + "/", wait_until="networkidle"); pg.wait_for_timeout(600)
        shot(pg, "fig01_landing", full=True)
        pg.goto(BASE + "/login", wait_until="networkidle"); pg.wait_for_timeout(400)
        shot(pg, "fig00_login")
        c.close()

        # ---------------- Analyst ----------------
        c = browser.new_context(viewport={"width": 1440, "height": 900})
        pg = login(c, ACCOUNTS["analyst"])
        shot(pg, "fig13_analyst_dashboard", full=True)

        pg.goto(BASE + "/demo", wait_until="networkidle"); pg.wait_for_timeout(700)
        shot(pg, "fig22_demo_page", full=True)

        # Analyst case workspace (pre-decision)
        pg.goto(BASE + f"/analyst/case/{rahul}", wait_until="networkidle"); pg.wait_for_timeout(700)
        shot(pg, "fig18_case_workspace_analyst", full=True)

        # Evidence viewer modal
        pg.click(".ev-tile >> nth=1"); pg.wait_for_timeout(500)
        shot(pg, "fig08_evidence_analysis")
        pg.keyboard.press("Escape"); pg.wait_for_timeout(300)

        # Run AI resolution: capture overlay mid-run and verdict
        pg.click("text=RUN AI RESOLUTION"); pg.wait_for_timeout(2500)
        shot(pg, "fig19_ai_resolution_running")
        pg.wait_for_timeout(15000)   # let all 10 stages finish
        shot(pg, "fig20_decision_verdict_overlay")
        pg.wait_for_timeout(700)
        shot(pg, "fig20b_decision_result_panel", full=True)
        c.close()

        # ---------------- Merchant ----------------
        c = browser.new_context(viewport={"width": 1440, "height": 900})
        pg = login(c, ACCOUNTS["merchant"])
        shot(pg, "fig14_merchant_portal", full=True)
        pg.goto(BASE + f"/merchant/case/{rahul}", wait_until="networkidle"); pg.wait_for_timeout(700)
        shot(pg, "fig07_merchant_case_evidence_upload", full=True)
        c.close()

        # ---------------- Card Member ----------------
        c = browser.new_context(viewport={"width": 1366, "height": 768})
        pg = login(c, ACCOUNTS["cardmember"])
        shot(pg, "fig16_cardmember_portal", full=True)
        pg.goto(BASE + f"/cardmember/case/{rahul}", wait_until="networkidle"); pg.wait_for_timeout(700)
        shot(pg, "fig17_cardmember_scoped", full=True)
        c.close()

        browser.close()
    print("All screenshots written to", OUT)


if __name__ == "__main__":
    run()
