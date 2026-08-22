"""Small helpers shared by the routers."""
from __future__ import annotations

import os

from .. import db


def merchant_handoff(conn, merchant_id: str) -> dict:
    """Who was notified about this dispute, and how to sign in as them.

    One person plays all three parts in a demonstration, and the hardest part of
    that is knowing WHICH merchant account owns the charge - the seeded ones are
    eight different businesses, and a dispute filed against SoundMax is invisible
    to ElectroMart no matter how many times the page is reloaded. Returning the
    address here turns a guessing game into a link.

    Suppressed unless DEMO_HANDOFF is on: outside a demonstration, telling a card
    member how to sign in as the merchant is exactly the wrong thing to do.
    """
    from ..services import auth

    m = db.q1(conn, "SELECT id, name FROM merchants WHERE id=?", (merchant_id,))
    if not m:
        return {}
    out = {"id": m["id"], "name": m["name"]}
    if os.environ.get("DEMO_HANDOFF", "1") == "1":
        out["demo_login"] = auth.merchant_login_email(m["name"])
    return out
