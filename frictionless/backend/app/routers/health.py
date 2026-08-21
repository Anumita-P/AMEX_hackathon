from fastapi import APIRouter, Depends

from ..system_info import resolve_ai_mode
from ..models.classification.factory import classifier_info
from ..models.vision.factory import vision_info
from ..models import nlp_preprocess
from ..services import access
from ..services.access import Actor, resolve_actor
from .. import config

router = APIRouter(tags=["system"])


@router.get("/api/health")
def health():
    # Liveness only; no internal detail. Intentionally public.
    return {"status": "ok", "product": config.PRODUCT_NAME,
            "tagline": config.PRODUCT_TAGLINE,
            "synthetic_data": True, "offline_first": True}


@router.get("/api/system")
def system(actor: Actor = Depends(resolve_actor)):
    # Runtime/diagnostic detail (model modes, backends) -> analyst-only.
    access.ensure_analyst(actor)
    ai = resolve_ai_mode()
    vis = vision_info()
    # Honest reporting: the "ai" block must not overclaim. Derive the vision
    # summary from the ACTUAL loaded factory state (per-stage), not from the
    # static capability check in resolve_ai_mode().
    pv, da = vis["product_verification"], vis["damage_assessment"]
    ai["vision_backend"] = (
        f"Stage A: {pv['model']} ({pv['mode']}) + Stage B: {da['model']} ({da['mode']})")
    ai["vision_stages"] = vis["stages"]
    return {
        "ai": ai,
        "classifier": classifier_info(),
        "vision": vis,
        "nlp_backend": nlp_preprocess.backend(),
        "classification_model": classifier_info().get("classification_backend"),
        "data_notice": "All records are synthetic prototype data. Each stage reports its "
                       "actual runtime mode (real/demo); a fallback never claims a model ran.",
    }
