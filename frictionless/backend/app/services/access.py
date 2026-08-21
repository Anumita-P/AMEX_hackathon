"""Centralized authorization / role scoping.

This is the SINGLE place that decides which disputes a caller may see. Today
the "identity" comes from a demo selector (query params). To move to real
authentication later, only :func:`resolve_actor` needs to change (e.g. read a
JWT/session and build the same :class:`Actor`). Everything downstream already
consumes the ``Actor`` object, so no other endpoint logic must be rewritten.

Roles:
    analyst      -> sees every dispute (complete overview)
    merchant     -> sees ONLY disputes where merchant_id == actor.merchant_id
    card_member  -> sees ONLY disputes where card_member_id == actor.card_member_id

Ownership failures raise 404 (not 403) on purpose so a caller cannot probe
whether another party's dispute even exists.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

from fastapi import HTTPException, Header, Query

from . import auth

ROLE_ANALYST = "analyst"
ROLE_MERCHANT = "merchant"
ROLE_CARD_MEMBER = "card_member"
VALID_ROLES = {ROLE_ANALYST, ROLE_MERCHANT, ROLE_CARD_MEMBER}


@dataclass
class Actor:
    """The resolved caller identity for this request."""
    role: str = ROLE_ANALYST
    merchant_id: str | None = None
    card_member_id: str | None = None

    @property
    def is_analyst(self) -> bool:
        return self.role == ROLE_ANALYST

    @property
    def is_merchant(self) -> bool:
        return self.role == ROLE_MERCHANT

    @property
    def is_card_member(self) -> bool:
        return self.role == ROLE_CARD_MEMBER


def _query_role_fallback_enabled() -> bool:
    """Legacy query-param identity (the old persona-selector mechanism).

    Disabled by default: with real authentication in place, an unauthenticated
    caller must NOT be able to pick a role/identity from the URL. The test
    suite and offline scripts re-enable it explicitly via the environment.
    """
    return os.environ.get("AUTH_ALLOW_QUERY_ROLES", "").strip().lower() in {"1", "true", "yes", "on"}


def resolve_actor(
    role: str = Query(ROLE_ANALYST, alias="role"),
    merchant_id: str | None = Query(None, alias="merchant_id"),
    card_member_id: str | None = Query(None, alias="card_member_id"),
    authorization: str | None = Header(None),
    access_token: str | None = Query(None, alias="access_token"),
) -> Actor:
    """FastAPI dependency: build the Actor for this request.

    A valid session token (Authorization header, or ``access_token`` query param
    where headers are unavailable, e.g. EventSource / anchor downloads) is
    authoritative. The legacy query-param identity is only honoured when
    explicitly enabled via AUTH_ALLOW_QUERY_ROLES (tests / offline tooling);
    otherwise an unauthenticated request is rejected with 401.
    """
    token = None
    if authorization and authorization.lower().startswith("bearer "):
        token = authorization.split(" ", 1)[1].strip()
    elif access_token:
        token = access_token
    if token:
        payload = auth.verify_token(token)
        if payload:
            return Actor(
                role=payload.get("role", ROLE_ANALYST),
                merchant_id=payload.get("merchant_id"),
                card_member_id=payload.get("card_member_id"),
            )
        raise HTTPException(status_code=401, detail="invalid or expired session")

    if not _query_role_fallback_enabled():
        raise HTTPException(status_code=401, detail="authentication required")

    role = (role or ROLE_ANALYST).lower()
    if role not in VALID_ROLES:
        raise HTTPException(status_code=400, detail="invalid role")
    if role == ROLE_MERCHANT and not merchant_id:
        raise HTTPException(status_code=400, detail="merchant_id is required for role=merchant")
    if role == ROLE_CARD_MEMBER and not card_member_id:
        raise HTTPException(status_code=400, detail="card_member_id is required for role=card_member")
    return Actor(role=role, merchant_id=merchant_id, card_member_id=card_member_id)


def scope_clauses(actor: Actor, alias: str = "d") -> tuple[list[str], list]:
    """Return (where_clauses, params) restricting ``alias`` to the actor's scope.

    Analyst -> no restriction. This is the one place the SQL filter lives, so
    every list/report query reuses identical logic.
    """
    if actor.is_analyst:
        return [], []
    if actor.is_merchant:
        return [f"{alias}.merchant_id = ?"], [actor.merchant_id]
    return [f"{alias}.card_member_id = ?"], [actor.card_member_id]


def ensure_can_view(dispute: dict | None, actor: Actor) -> None:
    """Raise 404 unless the actor may view this dispute row.

    A uniform 404 (rather than 403) avoids leaking whether another party's
    dispute exists when an id is guessed or swapped in the URL.
    """
    if dispute is None:
        raise HTTPException(status_code=404, detail="case not found")
    if actor.is_analyst:
        return
    if actor.is_merchant and dispute.get("merchant_id") != actor.merchant_id:
        raise HTTPException(status_code=404, detail="case not found")
    if actor.is_card_member and dispute.get("card_member_id") != actor.card_member_id:
        raise HTTPException(status_code=404, detail="case not found")


def ensure_analyst(actor: Actor) -> None:
    """Restrict an endpoint to analysts (e.g. overrides, global feedback)."""
    if not actor.is_analyst:
        raise HTTPException(status_code=403, detail="analyst access required")
