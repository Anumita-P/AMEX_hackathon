from fastapi import APIRouter, HTTPException, Header
from pydantic import BaseModel

from ..services import auth

router = APIRouter(tags=["auth"])


class LoginIn(BaseModel):
    email: str
    password: str


@router.post("/api/auth/login")
def login(body: LoginIn):
    account = auth.authenticate(body.email, body.password)
    if not account:
        # Uniform message; do not reveal which field was wrong.
        raise HTTPException(status_code=401, detail="Incorrect email or password")
    return {"token": auth.create_token(account), "user": auth.public_profile(account)}


@router.get("/api/auth/me")
def me(authorization: str | None = Header(None)):
    payload = _payload(authorization)
    if not payload:
        raise HTTPException(status_code=401, detail="not authenticated")
    return {"user": {k: payload.get(k) for k in
                     ("sub", "role", "display_name", "merchant_id", "card_member_id")},
            }


def _payload(authorization: str | None) -> dict | None:
    if not authorization or not authorization.lower().startswith("bearer "):
        return None
    return auth.verify_token(authorization.split(" ", 1)[1].strip())
