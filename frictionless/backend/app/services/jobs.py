"""Background resolution: the engine starts when a dispute is filed.

Why this exists
---------------
Resolution used to begin when an analyst opened a case and pressed a button.
That is a demonstration affordance wearing the costume of a product: it means
nothing happens to a customer's dispute until a human notices it, and it means
the analyst's queue is a pile of raw complaints rather than a pile of reasoned
recommendations waiting for judgement.

Filing now starts the pipeline immediately. The analyst arrives at a case that
has already been classified, gathered, analysed, scored and explained, and their
job is to agree, disagree, or handle the ones the engine escalated.

Threads, not a task queue - and why
-----------------------------------
A real deployment would put this on Celery/RQ behind Redis: jobs survive a
restart, many machines share the load, failures retry with backoff. That is two
extra services to install and run.

For a prototype that must start with one command on a laptop, a worker thread
per dispute is the honest trade. It is genuinely asynchronous - the caller gets
an immediate response and the work happens alongside - and it is genuinely
weaker: a restart loses in-flight jobs, and it will not scale past one process.
Both facts are reported by `queue_health()` rather than glossed, and the
interface here is deliberately the same shape a queue would expose, so swapping
one in later touches this file and nothing else.
"""
from __future__ import annotations

import threading
import time
import traceback
from dataclasses import dataclass, field, asdict

MAX_CONCURRENT = 2          # model inference is the bottleneck, not the thread

_lock = threading.Lock()
_jobs: dict[str, "Job"] = {}
_semaphore = threading.Semaphore(MAX_CONCURRENT)


@dataclass
class Job:
    dispute_id: str
    status: str = "queued"           # queued | running | done | failed
    stage: str | None = None         # the pipeline stage currently executing
    stage_index: int = 0
    total_stages: int = 11
    started_at: float | None = None
    finished_at: float | None = None
    action: str | None = None        # the outcome, once decided
    error: str | None = None
    events: list = field(default_factory=list)

    def public(self) -> dict:
        d = asdict(self)
        d.pop("events", None)
        d["elapsed_s"] = round((self.finished_at or time.time()) - self.started_at, 1) \
            if self.started_at else None
        d["progress"] = round(self.stage_index / self.total_stages, 2)
        return d


def status(dispute_id: str) -> dict | None:
    with _lock:
        job = _jobs.get(dispute_id)
        return job.public() if job else None


def all_status() -> list[dict]:
    with _lock:
        return [j.public() for j in _jobs.values()]


def queue_health() -> dict:
    """Honest reporting for the operations view."""
    with _lock:
        jobs = list(_jobs.values())
    running = sum(1 for j in jobs if j.status == "running")
    return {
        "backend": "in-process worker threads",
        "max_concurrent": MAX_CONCURRENT,
        "queued": sum(1 for j in jobs if j.status == "queued"),
        "running": running,
        "done": sum(1 for j in jobs if j.status == "done"),
        "failed": sum(1 for j in jobs if j.status == "failed"),
        "durable": False,
        "note": ("In-flight jobs are lost if the process restarts, and this does "
                 "not scale beyond one machine. Production would use a task queue "
                 "with persistence and retries."),
    }


def _count(status: str) -> None:
    try:
        from ..observability import metrics
        metrics.jobs_total.labels(status=status).inc()
    except Exception:
        pass


def _run(dispute_id: str) -> None:
    from .. import db
    from . import pipeline

    with _lock:
        job = _jobs[dispute_id]

    _semaphore.acquire()
    try:
        with _lock:
            job.status, job.started_at = "running", time.time()

        conn = db.connect()          # a thread must not share a connection

        def on_stage(ev: dict) -> None:
            with _lock:
                job.stage = ev.get("title")
                job.stage_index = ev.get("seq", job.stage_index)
                job.events.append(ev)

        result = pipeline.run_pipeline_sync(conn, dispute_id, emit=on_stage)
        with _lock:
            job.status = "done"
            job.action = result["decision"]["action"]
            job.finished_at = time.time()
        conn.close()
        _count(job.status)
    except Exception as exc:
        with _lock:
            job.status = "failed"
            job.error = f"{type(exc).__name__}: {exc}"
            job.finished_at = time.time()
        _count("failed")
        traceback.print_exc()
    finally:
        _semaphore.release()


def start(dispute_id: str) -> dict:
    """Queue a dispute for resolution. Returns immediately."""
    with _lock:
        existing = _jobs.get(dispute_id)
        if existing and existing.status in ("queued", "running"):
            return existing.public()
        _jobs[dispute_id] = Job(dispute_id=dispute_id)
    threading.Thread(target=_run, args=(dispute_id,), daemon=True,
                     name=f"resolve-{dispute_id}").start()
    with _lock:
        return _jobs[dispute_id].public()


def reset() -> None:
    """Test helper: forget all jobs."""
    with _lock:
        _jobs.clear()
