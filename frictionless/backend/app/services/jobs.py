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

import os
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
    phase: str = "all"               # intake | assessment | all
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
        # Intake is five stages, not eleven; dividing by the full count would
        # show a completed intake stuck at 45%.
        total = 5 if self.phase == "intake" else self.total_stages
        d["total_stages"] = total
        d["progress"] = 1.0 if self.status == "done" else \
            round(min(self.stage_index / total, 1.0), 2)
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

        result = pipeline.run_pipeline_sync(conn, dispute_id, emit=on_stage,
                                            phase=job.phase)
        with _lock:
            job.status = "done"
            # An intake run has no decision - it deliberately stops before the
            # case is weighed. Reporting "done" with a null action is the
            # accurate answer, and the UI reads `phase` to say which it was.
            dec = result.get("decision")
            job.action = dec["action"] if dec else None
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


def start(dispute_id: str, phase: str = "all") -> dict:
    """Queue a dispute for resolution. Returns immediately.

    ``phase`` is "intake" on filing (classify and ask both parties for
    evidence) and "assessment" once the evidence is in or the clocks have run
    out. See services/intake.py for who decides which.
    """
    with _lock:
        existing = _jobs.get(dispute_id)
        if existing and existing.status in ("queued", "running"):
            return existing.public()
        _jobs[dispute_id] = Job(dispute_id=dispute_id, phase=phase)
    threading.Thread(target=_run, args=(dispute_id,), daemon=True,
                     name=f"resolve-{dispute_id}").start()
    with _lock:
        return _jobs[dispute_id].public()


def reset() -> None:
    """Test helper: forget all jobs."""
    with _lock:
        _jobs.clear()


# ---------------------------------------------------------------------------
# Deadline sweep
# ---------------------------------------------------------------------------
# A case parked waiting for evidence has to be able to move on its own. Uploads
# and merchant responses push it forward (routers call intake.advance), but the
# case where NOBODY does anything is exactly the one that must not stall: the
# clock running out is itself an event, and the decision engine's burden-of-
# proof rules are written to handle a party that stayed silent.
#
# Same trade as the worker threads above: a real deployment would put this on a
# scheduler with persistence. An in-process ticker is honest for a prototype
# that starts with one command, and it stops when the process does.

SWEEP_SECONDS = float(os.environ.get("DEADLINE_SWEEP_SECONDS", "60"))

_sweeper: threading.Thread | None = None
_stop_sweeping = threading.Event()


def _sweep_loop() -> None:
    from .. import db
    from . import intake
    while not _stop_sweeping.wait(SWEEP_SECONDS):
        try:
            conn = db.connect()          # a thread must not share a connection
            try:
                intake.sweep(conn)
            finally:
                conn.close()
        except Exception:                # a sweep failure must not kill the loop
            traceback.print_exc()


def start_sweeper() -> bool:
    """Begin the deadline sweep. Idempotent; called once at startup."""
    global _sweeper
    if SWEEP_SECONDS <= 0:               # DEADLINE_SWEEP_SECONDS=0 disables it
        return False
    if _sweeper and _sweeper.is_alive():
        return True
    _stop_sweeping.clear()
    _sweeper = threading.Thread(target=_sweep_loop, daemon=True, name="deadline-sweep")
    _sweeper.start()
    return True


def stop_sweeper() -> None:
    _stop_sweeping.set()
