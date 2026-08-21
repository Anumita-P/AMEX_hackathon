"""Observability: Prometheus metrics for the resolution pipeline.

Optional, like every other capability in this system. If `prometheus-client`
is not installed the recording helpers become no-ops and `/metrics` explains
why rather than 500-ing.
"""
from .metrics import (METRICS_AVAILABLE, metrics_info, record_decision,
                      record_evidence, record_http, record_image_analysis, record_pipeline_run,
                      record_retrieval, record_stage, render_latest,
                      set_backend_state, track_request)

__all__ = [
    "METRICS_AVAILABLE", "metrics_info", "record_decision", "record_evidence",
    "record_http", "record_image_analysis", "record_pipeline_run", "record_retrieval",
    "record_stage", "render_latest", "set_backend_state", "track_request",
]
