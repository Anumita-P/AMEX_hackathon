import base64
import uuid

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel

from .. import config, db
from ..services import access, crypto, store
from ..services.access import Actor, resolve_actor

router = APIRouter(tags=["evidence"])


class UploadIn(BaseModel):
    dispute_id: str
    filename: str
    content_b64: str
    title: str = "Uploaded receipt"
    item: str = "uploaded_receipt"


def _load_evidence(conn, evidence_id: str) -> dict:
    ev = db.q1(conn, "SELECT * FROM evidence WHERE id=?", (evidence_id,))
    if not ev:
        raise HTTPException(404, "evidence not found")
    return ev


@router.get("/api/evidence/{evidence_id}")
def evidence_detail(evidence_id: str, actor: Actor = Depends(resolve_actor)):
    conn = db.get_db()
    ev = _load_evidence(conn, evidence_id)
    # Ownership is enforced through the parent dispute (uniform 404 if not owned).
    dispute = db.q1(conn, "SELECT * FROM disputes WHERE id=?", (ev["dispute_id"],))
    access.ensure_can_view(dispute, actor)
    ev["data"] = db.jloads(ev["data_json"])
    ev["ai_analysis"] = db.jloads(ev["ai_analysis_json"])
    from ..services import audit
    audit.log(conn, actor.role, "evidence_viewed", "evidence", evidence_id,
              reason="Evidence detail opened")
    case = db.q1(conn, "SELECT case_no, internal_type FROM disputes WHERE id=?", (ev["dispute_id"],))
    return {**ev, "case": case}


@router.post("/api/evidence/upload")
def upload_receipt(body: UploadIn, actor: Actor = Depends(resolve_actor)):
    """Encrypt a receipt/document at rest and attach it as evidence.

    The blob is stored under the private secure store (never served statically);
    it can only be read back through the authorized download endpoint.
    """
    conn = db.get_db()
    dispute = db.q1(conn, "SELECT * FROM disputes WHERE id=?", (body.dispute_id,))
    access.ensure_can_view(dispute, actor)

    if not crypto.is_configured():
        raise HTTPException(
            503, f"encryption not configured: set {crypto.KEY_ENV_VAR} "
                 "(see .env.example). Refusing to store plaintext.")
    try:
        raw = base64.b64decode(body.content_b64, validate=True)
    except Exception:
        raise HTTPException(400, "content_b64 is not valid base64")
    if not raw:
        raise HTTPException(400, "empty file")

    token = crypto.encrypt_bytes(raw)
    eid = f"EV-{uuid.uuid4().hex[:10]}"
    config.SECURE_EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    (config.SECURE_EVIDENCE_DIR / f"{eid}.enc").write_bytes(token)

    data = {
        "stored": "encrypted-at-rest",
        "algorithm": crypto.ALGORITHM_LABEL,
        "original_filename": body.filename,
        "size_bytes": len(raw),
    }
    conn.execute(
        "INSERT INTO evidence (id, dispute_id, item, kind, source, title, asset_path, "
        "data_json, verified, acquired_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
        (eid, body.dispute_id, body.item, "upload", actor.role, body.title, None,
         db.jdumps(data), 0, db.now_iso()))
    conn.commit()
    from ..services import audit, intake
    audit.log(conn, actor.role, "evidence_uploaded_encrypted", "dispute", body.dispute_id,
              after={"evidence_id": eid, "filename": body.filename,
                     "storage": "encrypted-at-rest"}, reason="Receipt upload")

    # The request for this item has been answered - retire it, so the alert
    # telling them to send it stops sitting in their feed after they have.
    from ..services import notifications
    notifications.resolve_for_item(conn, body.dispute_id, body.item)

    # Every upload may be the one that completes the picture. Checking here is
    # what makes the wait end by itself: nobody has to notice that the last
    # photograph arrived and press something.
    gate = intake.advance(conn, body.dispute_id)
    return {"id": eid, "stored": "encrypted-at-rest", "algorithm": crypto.ALGORITHM_LABEL,
            "size_bytes": len(raw),
            "assessment_started": gate["started"], "waiting_for": gate["reason"]}


@router.get("/api/evidence/{evidence_id}/download")
def download_evidence(evidence_id: str, actor: Actor = Depends(resolve_actor)):
    """Decrypt and stream an encrypted-at-rest upload, only after role/ownership
    authorization succeeds. Demo static assets are NOT served from here."""
    conn = db.get_db()
    ev = _load_evidence(conn, evidence_id)
    dispute = db.q1(conn, "SELECT * FROM disputes WHERE id=?", (ev["dispute_id"],))
    access.ensure_can_view(dispute, actor)

    if ev["kind"] != "upload":
        raise HTTPException(404, "evidence not found")
    blob = config.SECURE_EVIDENCE_DIR / f"{evidence_id}.enc"
    if not blob.exists():
        raise HTTPException(404, "evidence not found")
    try:
        raw = crypto.decrypt_bytes(blob.read_bytes())
    except Exception:
        raise HTTPException(500, "unable to decrypt evidence")
    from ..services import audit
    audit.log(conn, actor.role, "evidence_downloaded", "evidence", evidence_id,
              reason="Protected document downloaded")
    data = db.jloads(ev["data_json"]) or {}
    filename = data.get("original_filename") or f"{evidence_id}.bin"
    return Response(
        content=raw, media_type="application/octet-stream",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'})
