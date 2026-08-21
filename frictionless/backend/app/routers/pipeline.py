from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse

from .. import db
from ..services import access, pipeline
from ..services.access import Actor, resolve_actor

router = APIRouter(tags=["pipeline"])


@router.get("/api/cases/{case_id}/resolve/stream")
def resolve_stream(case_id: str, actor: Actor = Depends(resolve_actor)):
    """Run the resolution pipeline for a case (SSE).

    Authenticated + analyst-only: running the pipeline is an internal
    operational action, and its stage events expose internal workflow detail.
    Browsers reach this via EventSource, which cannot send headers, so the
    session token may also arrive as ``access_token`` (handled by resolve_actor).
    """
    conn = db.connect()  # dedicated connection for the pipeline thread
    dispute = db.q1(conn, "SELECT * FROM disputes WHERE id=?", (case_id,))
    access.ensure_can_view(dispute, actor)   # uniform 404 outside the actor's scope
    access.ensure_analyst(actor)

    async def gen():
        async for chunk in pipeline.stream_events(conn, case_id):
            yield chunk
        conn.close()

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
