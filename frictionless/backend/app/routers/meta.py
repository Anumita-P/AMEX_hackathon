from fastapi import APIRouter, Depends
from fastapi.responses import PlainTextResponse

from .. import config, db
from ..services import access
from ..services.access import Actor, resolve_actor

router = APIRouter(tags=["meta"])


def _analyst(actor: Actor = Depends(resolve_actor)) -> Actor:
    # Internal taxonomy / mapping / validation diagnostics -> analyst-only.
    access.ensure_analyst(actor)
    return actor


@router.get("/api/taxonomy")
def taxonomy(_: Actor = Depends(_analyst)):
    return config.taxonomy()


@router.get("/api/network-codes")
def network_codes(_: Actor = Depends(_analyst)):
    return config.network_mapping()["networks"]


@router.get("/api/mapping")
def mapping(_: Actor = Depends(_analyst)):
    conn = db.get_db()
    return {"supplied_mapping": config.network_mapping()["mappings"],
            "loaded": db.q(conn, "SELECT * FROM network_mappings")}


@router.get("/api/validation/taxonomy-report", response_class=PlainTextResponse)
def taxonomy_report(_: Actor = Depends(_analyst)):
    path = config.VALIDATION_DIR / "taxonomy_validation_report.md"
    return path.read_text(encoding="utf-8") if path.exists() else "report not generated yet"


@router.get("/api/validation/data-quality")
def data_quality(_: Actor = Depends(_analyst)):
    import json
    path = config.VALIDATION_DIR / "data_quality_report.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
