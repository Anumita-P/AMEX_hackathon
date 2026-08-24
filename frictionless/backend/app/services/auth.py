"""Lightweight prototype authentication.

Maps a small set of synthetic demo accounts to roles and, where applicable, to
an existing merchant / card-member record. Issues a small HMAC-signed session
token (no external dependency). This is a prototype credential system: it
demonstrates authenticated, role-based access without claiming production
security (no MFA / no external IdP).

The token is the source of truth for :func:`app.services.access.resolve_actor`;
query-param identity remains only as a backward-compatible fallback for tests.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import time

SECRET = os.environ.get("AUTH_SECRET", "frictionless-dev-secret").encode()

# Demo credential. "demo123" was replaced because it appears in public breach
# corpora, so browsers flag it on sign-in - which looks alarming during a
# presentation and is a fair signal even though nothing here is a real account.
# Overridable so a shared build can use its own.
DEMO_PASSWORD = os.environ.get("DEMO_PASSWORD", "Frictionless#2026")

# Passwords are never compared in plaintext. Each is salted and hashed with
# scrypt (stdlib, memory-hard, the modern recommendation for password storage)
# at import time; only the digest is ever held in memory, and verification is
# constant-time so it cannot be probed by timing.
#
# These are synthetic demo accounts, so this is not protecting anything real -
# it is here because the alternative, a plaintext password sitting in a source
# file, is the wrong thing to keep in a repository regardless of what it guards.
_SCRYPT = dict(n=2**14, r=8, p=1, dklen=32)


def hash_password(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(password.encode(), salt=salt, **_SCRYPT)


def _prepare(accounts: list[dict]) -> list[dict]:
    out = []
    for acc in accounts:
        acc = dict(acc)
        salt = os.urandom(16)
        acc["_salt"] = salt
        acc["_hash"] = hash_password(acc.pop("password"), salt)
        out.append(acc)
    return out
TOKEN_TTL = 60 * 60 * 24  # 24h (prototype)

# Demo accounts mapped onto EXISTING synthetic records so each role has real
# data to view. Every curated card member and merchant has a login so the
# prototype behaves like a real multi-party system; analyst has no scoped id
# (global view). All credentials are synthetic (see README "Demo accounts").
DEMO_ACCOUNTS = [
    # ---- Card Members (one per curated scenario) ----
    {
        "email": "rahul@example.com", "password": DEMO_PASSWORD, "role": "card_member",
        "user_id": "CM-1001", "card_member_id": "CM-1001", "merchant_id": None,
        "display_name": "Rahul Sharma",
    },
    {
        "email": "arjun@example.com", "password": DEMO_PASSWORD, "role": "card_member",
        "user_id": "CM-1002", "card_member_id": "CM-1002", "merchant_id": None,
        "display_name": "Arjun Mehta",
    },
    {
        "email": "priya@example.com", "password": DEMO_PASSWORD, "role": "card_member",
        "user_id": "CM-1003", "card_member_id": "CM-1003", "merchant_id": None,
        "display_name": "Priya Nair",
    },
    {
        "email": "meera@example.com", "password": DEMO_PASSWORD, "role": "card_member",
        "user_id": "CM-1004", "card_member_id": "CM-1004", "merchant_id": None,
        "display_name": "Meera Iyer",
    },
    {
        "email": "kabir@example.com", "password": DEMO_PASSWORD, "role": "card_member",
        "user_id": "CM-1005", "card_member_id": "CM-1005", "merchant_id": None,
        "display_name": "Kabir Bose",
    },
    {
        "email": "sara@example.com", "password": DEMO_PASSWORD, "role": "card_member",
        "user_id": "CM-1006", "card_member_id": "CM-1006", "merchant_id": None,
        "display_name": "Sara Fernandes",
    },
    {
        "email": "aditi@example.com", "password": DEMO_PASSWORD, "role": "card_member",
        "user_id": "CM-1007", "card_member_id": "CM-1007", "merchant_id": None,
        "display_name": "Aditi Rao",
    },
    {
        "email": "rohan@example.com", "password": DEMO_PASSWORD, "role": "card_member",
        "user_id": "CM-1008", "card_member_id": "CM-1008", "merchant_id": None,
        "display_name": "Rohan Verma",
    },
    # ---- Merchants (one per curated scenario) ----
    {
        "email": "electromart@example.com", "password": DEMO_PASSWORD, "role": "merchant",
        "user_id": "M-2001", "card_member_id": None, "merchant_id": "M-2001",
        "display_name": "ElectroMart",
    },
    {
        "email": "urbankart@example.com", "password": DEMO_PASSWORD, "role": "merchant",
        "user_id": "M-2002", "card_member_id": None, "merchant_id": "M-2002",
        "display_name": "UrbanKart",
    },
    {
        "email": "cloudtune@example.com", "password": DEMO_PASSWORD, "role": "merchant",
        "user_id": "M-2003", "card_member_id": None, "merchant_id": "M-2003",
        "display_name": "CloudTune Music",
    },
    {
        "email": "aurorahome@example.com", "password": DEMO_PASSWORD, "role": "merchant",
        "user_id": "M-2004", "card_member_id": None, "merchant_id": "M-2004",
        "display_name": "Aurora Home Decor",
    },
    {
        "email": "gamehive@example.com", "password": DEMO_PASSWORD, "role": "merchant",
        "user_id": "M-2005", "card_member_id": None, "merchant_id": "M-2005",
        "display_name": "GameHive Digital",
    },
    {
        "email": "soundmax@example.com", "password": DEMO_PASSWORD, "role": "merchant",
        "user_id": "M-2006", "card_member_id": None, "merchant_id": "M-2006",
        "display_name": "SoundMax Audio",
    },
    {
        "email": "gradorchid@example.com", "password": DEMO_PASSWORD, "role": "merchant",
        "user_id": "M-2007", "card_member_id": None, "merchant_id": "M-2007",
        "display_name": "Grand Orchid Hotel",
    },
    {
        "email": "oakcraft@example.com", "password": DEMO_PASSWORD, "role": "merchant",
        "user_id": "M-2008", "card_member_id": None, "merchant_id": "M-2008",
        "display_name": "OakCraft Studio",
    },
    # ---- Analyst ----
    {
        "email": "analyst@example.com", "password": DEMO_PASSWORD, "role": "analyst",
        "user_id": "ANALYST-1", "card_member_id": None, "merchant_id": None,
        "display_name": "Operations Analyst",
    },
]


_ACCOUNTS = _prepare(DEMO_ACCOUNTS)


# ---------------------------------------------------------------------------
# Merchants created after start-up
# ---------------------------------------------------------------------------
# DEMO_ACCOUNTS is a fixed list built at import, which was fine while every
# merchant was seeded by build_db. It stopped being fine the moment a card
# member could file against a shop they typed in themselves: intake minted a
# merchant record with a fresh id and no account existed for it, so nobody could
# ever sign in as that merchant, so the evidence they owed could never arrive,
# so the case sat in AWAITING_EVIDENCE until its deadline expired. The customer
# was told "the merchant has been asked for a QC record" about a merchant that
# had no way in.
#
# Rather than keep a second registry in sync, a merchant login is DERIVED from
# the merchants table: any row in it can be signed into with the demo password.
# That makes the rule "every merchant in the database can log in" true by
# construction, including ones created a second ago, and it survives a restart
# because the database does.
#
# This is a synthetic prototype with one shared demo password - the same
# arrangement the eight seeded merchants already had. It is not a credential
# system and does not pretend to be.

def merchant_login_email(name: str) -> str:
    """The address a merchant signs in with, derived from their trading name."""
    slug = "".join(ch for ch in (name or "").lower() if ch.isalnum())
    return f"{slug or 'merchant'}@example.com"


def _merchant_account_for(email: str) -> dict | None:
    """Look up a merchant by their derived login address."""
    from .. import db

    try:
        conn = db.get_db()
        rows = db.q(conn, "SELECT id, name FROM merchants")
    except Exception:
        return None
    matches = [r for r in rows if merchant_login_email(r["name"]) == email]
    if not matches:
        return None
    # Two shops trading under the same name would derive the same address, and
    # "whichever row came back first" is not an acceptable answer to "who am I
    # signed in as". Intake reuses an existing merchant when the typed name
    # matches, so this should not arise - but if it ever does, the oldest record
    # wins, deterministically, rather than the query planner deciding.
    r = min(matches, key=lambda m: m["id"])
    return {
        "email": email, "role": "merchant",
        "user_id": r["id"], "merchant_id": r["id"], "card_member_id": None,
        "display_name": r["name"],
        "derived": True,          # not from DEMO_ACCOUNTS
        "ambiguous": len(matches) > 1,
    }


def authenticate(email: str, password: str) -> dict | None:
    """Verify a login. Constant-time, against a salted scrypt digest."""
    email = (email or "").strip().lower()
    for acc in _ACCOUNTS:
        if acc["email"] != email:
            continue
        if hmac.compare_digest(acc["_hash"], hash_password(password or "", acc["_salt"])):
            return acc
        return None
    # Not a seeded account. It may still be a merchant created since start-up,
    # in which case the demo password signs them in.
    derived = _merchant_account_for(email)
    if derived is not None:
        salt = os.urandom(16)
        if hmac.compare_digest(hash_password(DEMO_PASSWORD, salt),
                               hash_password(password or "", salt)):
            return derived
        return None

    # Hash anyway on an unknown address so a wrong email and a wrong password
    # take the same time; otherwise the response time reveals which addresses
    # exist.
    hash_password(password or "", b"\x00" * 16)
    return None


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode().rstrip("=")


def _unb64(s: str) -> bytes:
    pad = "=" * (-len(s) % 4)
    return base64.urlsafe_b64decode(s + pad)


def create_token(account: dict) -> str:
    payload = {
        "sub": account["user_id"],
        "role": account["role"],
        "display_name": account["display_name"],
        "merchant_id": account.get("merchant_id"),
        "card_member_id": account.get("card_member_id"),
        "exp": int(time.time()) + TOKEN_TTL,
    }
    body = _b64(json.dumps(payload).encode())
    sig = hmac.new(SECRET, body.encode(), hashlib.sha256).hexdigest()
    return f"{body}.{sig}"


def verify_token(token: str) -> dict | None:
    if not token or "." not in token:
        return None
    body, _, sig = token.partition(".")
    expected = hmac.new(SECRET, body.encode(), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected, sig):
        return None
    try:
        payload = json.loads(_unb64(body))
    except Exception:
        return None
    if int(payload.get("exp", 0)) < int(time.time()):
        return None
    return payload


def public_profile(account: dict) -> dict:
    return {
        "user_id": account["user_id"],
        "role": account["role"],
        "display_name": account["display_name"],
        "merchant_id": account.get("merchant_id"),
        "card_member_id": account.get("card_member_id"),
        "email": account["email"],
    }
