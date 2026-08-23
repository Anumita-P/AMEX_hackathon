"""Frictionless - evidence-first dispute & chargeback resolution.

FastAPI application. Serves:
  /api/*     - backend API (offline-first, SQLite)
  /assets/*  - synthetic demo evidence (images + documents)
  /*         - the built React frontend (backend/static)

Prototype storage is SQLite; the production architecture (PostgreSQL +
Neo4j + Kafka) is documented in docs/ARCHITECTURE.md.
"""
from __future__ import annotations

import time
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from . import config, db
from .routers import (health, cases, pipeline, evidence, merchant, analyst,
                      analytics, meta, reports, auth, rules_review)

app = FastAPI(
    title="Frictionless - Dispute & Chargeback Resolution",
    description=("Evidence-first AI decision support for chargebacks. "
                 "ML for understanding, rules for deciding, humans for uncertainty. "
                 "All data synthetic; models marked DEMO use deterministic inference."),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # dev convenience; lock down in production
    allow_methods=["*"],
    allow_headers=["*"],
)

for r in (health.router, auth.router, cases.router, pipeline.router, evidence.router,
          merchant.router, analyst.router, analytics.router, meta.router,
          reports.router, rules_review.router):
    app.include_router(r)

# Synthetic demo evidence (images + document previews)
# Prove the deployment is what it claims before serving anything. Under
# AI_MODE=strict this raises rather than allowing a silent downgrade.
from . import startup as _startup  # noqa: E402
_startup.enforce()

# --- Prometheus ------------------------------------------------------------
# Series names match the dashboards and alert rules in ops/, so those panels
# light up against this pipeline instead of a second vocabulary.
from fastapi import Request  # noqa: E402
from fastapi.responses import Response  # noqa: E402

from .observability import metrics as _metrics  # noqa: E402


@app.middleware("http")
async def _record_request(request: Request, call_next):
    started = time.perf_counter()
    response = await call_next(request)
    # The route TEMPLATE, never the resolved path: /api/cases/{case_id} keeps
    # cardinality at one series, where the raw path would create one per case.
    route = request.scope.get("route")
    path = getattr(route, "path", request.url.path)
    _metrics.http_requests.labels(method=request.method, path=path,
                                  status=str(response.status_code)).inc()
    _metrics.stage_duration.labels(stage="http").observe(time.perf_counter() - started)
    return response


@app.get("/metrics", include_in_schema=False)
def prometheus_metrics():
    """Scrape target. Deliberately unauthenticated and bound to the app: in a
    real deployment this port is reachable only from inside the network."""
    from .services import jobs
    h = jobs.queue_health()
    _metrics.jobs_inflight.set(h["queued"] + h["running"])
    body, content_type = _metrics.render()
    return Response(content=body, media_type=content_type)

app.mount("/assets/evidence_images",
          StaticFiles(directory=str(config.DEMO_ASSETS_DIR / "evidence_images")), name="images")
app.mount("/assets/evidence_documents",
          StaticFiles(directory=str(config.DEMO_ASSETS_DIR / "evidence_documents")), name="documents")

# Reference-library thumbnails (read-only). Mounted so the evidence viewer can
# display the labelled images a photo was matched against - a citation a human
# can look at, rather than a similarity score they have to take on trust.
# Guarded: the library is an optional build artefact, absent on a fresh clone.
_REFERENCE_DIR = config.ROOT / "corpus" / "damage_reference" / "images"
if _REFERENCE_DIR.is_dir():
    app.mount("/reference", StaticFiles(directory=str(_REFERENCE_DIR)), name="reference")


@app.on_event("startup")
def startup() -> None:
    if not config.DB_PATH.exists():
        raise RuntimeError(
            f"Database not found at {config.DB_PATH}. Run: python scripts/build_db.py")
    # Idempotently add role-scoped indexes to databases built before they existed.
    conn = db.connect()
    try:
        db.ensure_indexes(conn)
    finally:
        conn.close()
    # A case waiting on evidence must be able to move when a deadline passes,
    # not only when someone uploads something. See services/jobs.start_sweeper.
    from .services import jobs
    if jobs.start_sweeper():
        print(f"  deadline sweep every {jobs.SWEEP_SECONDS:.0f}s")


# ---- serve the built React frontend (offline, no CDN needed) ----------------
# Vite builds with base=/app-assets/, so JS/CSS live under /app-assets/assets/.
# The SPA catch-all serves index.html for client routes (e.g. /demo, /analyst/...).
STATIC_DIR = Path(__file__).resolve().parents[1] / "static"
if STATIC_DIR.exists():
    app.mount("/app-assets", StaticFiles(directory=str(STATIC_DIR)), name="static-assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    def spa(full_path: str):
        # Serve a real built file if one exists (defensive), else fall back to
        # index.html so React Router owns the path.
        candidate = (STATIC_DIR / full_path).resolve()
        try:
            if candidate.is_file() and candidate.relative_to(STATIC_DIR.resolve()):
                return FileResponse(str(candidate))
        except ValueError:
            pass
        return FileResponse(str(STATIC_DIR / "index.html"))
