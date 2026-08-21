"""Frictionless - evidence-first dispute & chargeback resolution.

FastAPI application. Serves:
  /api/*     - backend API (offline-first, SQLite)
  /assets/*  - synthetic demo evidence (images + documents)
  /*         - the built React frontend (backend/static)

Prototype storage is SQLite; the production architecture (PostgreSQL +
Neo4j + Kafka) is documented in docs/ARCHITECTURE.md.
"""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, Response

from . import config, db
from .observability import metrics
from .routers import (health, cases, pipeline, evidence, merchant, analyst,
                      analytics, meta, reports, auth)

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
          reports.router):
    app.include_router(r)

@app.middleware("http")
async def _observe(request: Request, call_next):
    """Record request rate and latency.

    The route TEMPLATE is used as the label (`/api/cases/{case_id}`), never the
    resolved path - otherwise every dispute id becomes its own time series and
    Prometheus cardinality explodes.
    """
    import time as _time

    started = _time.perf_counter()
    response = await call_next(request)

    # Read the route AFTER call_next: `scope["route"]` is only populated once
    # the router has matched. Unmatched requests (404 scans) collapse to a
    # single "unmatched" label rather than minting a series per probed URL.
    route = request.scope.get("route")
    endpoint = getattr(route, "path", None) or "unmatched"
    metrics.record_http(request.method, endpoint, response.status_code,
                        _time.perf_counter() - started)
    return response


@app.get("/metrics", include_in_schema=False)
def prometheus_metrics() -> Response:
    """Prometheus scrape endpoint.

    Unauthenticated and on the same port: right for a prototype, wrong for
    production, where it belongs on an internal port or behind auth.
    """
    payload, content_type = metrics.render_latest()
    return Response(content=payload, media_type=content_type)


# Synthetic demo evidence (images + document previews)
app.mount("/assets/evidence_images",
          StaticFiles(directory=str(config.DEMO_ASSETS_DIR / "evidence_images")), name="images")
app.mount("/assets/evidence_documents",
          StaticFiles(directory=str(config.DEMO_ASSETS_DIR / "evidence_documents")), name="documents")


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
