"""Analyst review of rulebook-derived evidence requirements.

Three endpoints, and the order matters:

    POST /api/rules/refresh   re-read the regulations and re-derive a PROPOSAL
    GET  /api/rules/review    show the proposal against what is in force
    POST /api/rules/promote   write only the rows the analyst accepted

There is deliberately no endpoint that does all three. A button that fetched the
rulebook and updated `evidence_rules.yaml` in one step would let a PDF parse
change what evidence a dispute requires with nobody looking - and the current
extraction already demonstrates why that is unsafe: C32 (goods damaged or
defective) yields zero merchant requirements because the parser lost a section.
Applied unreviewed, the merchant would be asked for nothing on every damage
dispute and would discharge their burden by default.

Analyst-only throughout. Changing the evidence matrix changes which disputes can
auto-resolve, which is the most consequential setting in the product.
"""
from __future__ import annotations

import subprocess
import sys

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from .. import config, db
from ..services import access
from ..services.access import Actor, resolve_actor

router = APIRouter()


class Selection(BaseModel):
    internal_type: str
    item: str
    party: str = "merchant"
    kind: str = "document"
    critical: bool = False
    requirement: str | None = None
    citation: str | None = None
    version_sha256: str | None = None


class PromoteIn(BaseModel):
    selections: list[Selection]


@router.get("/api/rules/review")
def rules_review(internal_type: str | None = None,
                 actor: Actor = Depends(resolve_actor)):
    """What the rulebook requires, against what this system currently asks for.

    Pure read - it writes nothing. `internal_type` narrows the review to one
    dispute type; omitted, every type with a derived counterpart is returned.
    """
    access.ensure_analyst(actor)
    from ..rules import requirement_review

    types = [internal_type] if internal_type else None
    return requirement_review.review(types)


@router.post("/api/rules/refresh")
def rules_refresh(actor: Actor = Depends(resolve_actor)):
    """Re-derive the proposal from the rule corpus. Changes no runtime config.

    Writes only `configuration/evidence_rules_derived.yaml`, which nothing reads
    at decision time. The analyst then reviews and promotes.
    """
    access.ensure_analyst(actor)
    script = config.ROOT / "scripts" / "derive_evidence_rules.py"
    if not script.exists():
        raise HTTPException(500, "derive_evidence_rules.py is missing")
    try:
        proc = subprocess.run([sys.executable, str(script)], cwd=config.ROOT,
                              capture_output=True, text=True, timeout=300)
    except subprocess.TimeoutExpired:
        raise HTTPException(504, "derivation timed out")
    if proc.returncode != 0:
        # The corpus may simply not be fetched on this machine; say which.
        raise HTTPException(
            500, f"derivation failed: {(proc.stderr or proc.stdout)[-400:]}")

    from ..rules import requirement_review
    out = requirement_review.review(None)
    return {
        "refreshed": True,
        "output": (proc.stdout or "").strip()[-600:],
        "source": out.get("source"),
        "version_sha256": out.get("version_sha256"),
        "totals": out.get("totals"),
        "extraction_warnings": out.get("extraction_warnings"),
        "note": ("Nothing in the runtime changed. Review the proposal and "
                 "promote the rows you accept."),
    }


@router.post("/api/rules/promote")
def rules_promote(body: PromoteIn, actor: Actor = Depends(resolve_actor)):
    """Write the accepted rows into the evidence matrix, with their citations."""
    access.ensure_analyst(actor)
    if not body.selections:
        raise HTTPException(400, "no selections")
    from ..rules import requirement_review
    from ..services import audit

    who = getattr(actor, "display_name", None) or getattr(actor, "user_id", "analyst")
    result = requirement_review.promote(
        [s.model_dump() for s in body.selections], actor=str(who))

    # Changing what evidence a dispute requires is a governance action: it must
    # be attributable, and it must say what it was justified by.
    conn = db.get_db()
    for entry in result["applied"]:
        audit.log(conn, str(who), "evidence_requirement_promoted", "config",
                  entry["internal_type"],
                  after={"item": entry["item"], "source": entry["source"],
                         "critical": entry["critical"],
                         "derived_from": entry.get("derived_from")},
                  reason=("Promoted from the published regulations via the "
                          "analyst review screen"))
    conn.commit()
    return result
