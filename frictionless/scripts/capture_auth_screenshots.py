"""Capture screenshots of the authenticated product experience.

Drives the LIVE app through the real login form (email + password), one
session per demo account, and screenshots each role's workspace.

    python scripts/capture_auth_screenshots.py   # backend must be running
"""
import os

from playwright.sync_api import sync_playwright

BASE = "http://127.0.0.1:8000"
OUT = "docs/figures"
os.makedirs(OUT, exist_ok=True)


def login(ctx, email, password="demo123"):
    page = ctx.new_page()
    page.goto(BASE + "/login", wait_until="networkidle")
    page.fill("#email", email)
    page.fill("#password", password)
    page.click("button[type=submit]")
    page.wait_for_load_state("networkidle")
    page.wait_for_timeout(700)
    return page


def run():
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)

        # ---- login page (signed-out state) ----
        c = browser.new_context(viewport={"width": 1366, "height": 800})
        pg = c.new_page()
        pg.goto(BASE + "/login", wait_until="networkidle")
        pg.wait_for_timeout(400)
        pg.screenshot(path=f"{OUT}/auth01_login.png")
        print("captured auth01_login")
        pg.get_by_role("button", name="Demo accounts").click()
        pg.wait_for_timeout(250)
        pg.screenshot(path=f"{OUT}/auth02_login_demo_accounts.png")
        print("captured auth02_login_demo_accounts")
        c.close()

        # ---- Card Member ----
        c = browser.new_context(viewport={"width": 1366, "height": 800})
        pg = login(c, "rahul@example.com")
        pg.screenshot(path=f"{OUT}/auth03_cardmember_portal.png", full_page=True)
        print("captured auth03_cardmember_portal")
        pg.locator("table tbody tr").first.click()
        pg.wait_for_load_state("networkidle"); pg.wait_for_timeout(600)
        pg.screenshot(path=f"{OUT}/auth04_cardmember_case.png", full_page=True)
        print("captured auth04_cardmember_case")
        c.close()

        # ---- Merchant ----
        c = browser.new_context(viewport={"width": 1440, "height": 900})
        pg = login(c, "electromart@example.com")
        pg.screenshot(path=f"{OUT}/auth05_merchant_portal.png", full_page=True)
        print("captured auth05_merchant_portal")
        pg.locator("table tbody tr").first.click()
        pg.wait_for_load_state("networkidle"); pg.wait_for_timeout(700)
        pg.screenshot(path=f"{OUT}/auth06_merchant_case.png", full_page=True)
        print("captured auth06_merchant_case")
        # open the evidence viewer (protected receipt presentation)
        pg.locator(".ev-tile").first.click()
        pg.wait_for_timeout(500)
        pg.screenshot(path=f"{OUT}/auth07_merchant_evidence_viewer.png")
        print("captured auth07_merchant_evidence_viewer")
        c.close()

        # ---- Analyst ----
        c = browser.new_context(viewport={"width": 1440, "height": 900})
        pg = login(c, "analyst@example.com")
        pg.screenshot(path=f"{OUT}/auth08_analyst_dashboard.png", full_page=True)
        print("captured auth08_analyst_dashboard")
        c.close()

        browser.close()
    print("done")


if __name__ == "__main__":
    run()
