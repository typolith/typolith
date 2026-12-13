"""In-memory manager for background book geometry rectification jobs."""

from __future__ import annotations

import threading
import time
import uuid
from typing import Any, Literal


class GeometryJobManager:
    """Thread-safe in-memory geometry job manager.

    Jobs are tracked by a short identifier. Only one job may run at a time,
    and completed/failed/cancelled jobs are trimmed to a bounded history.
    """

    def __init__(self, max_finished_jobs: int = 20) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._started_mono: dict[str, float] = {}
        self._cancel_events: dict[str, threading.Event] = {}
        self._active_job_id: str | None = None
        self._max_finished_jobs = max(1, int(max_finished_jobs))

    def _snapshot_locked(self, job_id: str) -> dict[str, Any]:
        """Return a copy of a job, refreshing elapsed time when running."""
        job = self._jobs[job_id]
        snapshot = dict(job)
        if snapshot.get("status") == "running":
            started = self._started_mono.get(job_id)
            if started is not None:
                snapshot["elapsed_sec"] = round(time.monotonic() - started, 3)
        return snapshot

    def _trim_finished_locked(self) -> None:
        """Evict oldest finished jobs beyond the configured history limit."""
        finished = [
            job_id
            for job_id, job in self._jobs.items()
            if job.get("status") != "running"
        ]
        excess = len(finished) - self._max_finished_jobs
        if excess <= 0:
            return
        finished.sort(
            key=lambda job_id: float(self._jobs[job_id].get("started_at", 0.0))
        )
        for job_id in finished[:excess]:
            self._jobs.pop(job_id, None)
            self._started_mono.pop(job_id, None)
            self._cancel_events.pop(job_id, None)

    def start_job(
        self,
        project: Any,
        *,
        page_ids: list[str] | None = None,
        mode: Literal["auto", "force"] = "auto",
        deskew: bool = True,
        dewarp: bool = True,
        perspective: bool = True,
        cleanup_shadows: bool = False,
        suppress_bleedthrough: bool = False,
    ) -> dict[str, Any]:
        """Start a geometry rectification job and return its initial snapshot."""
        with self._lock:
            if self._active_job_id is not None:
                active = self._jobs.get(self._active_job_id)
                if active is not None and active.get("status") == "running":
                    raise RuntimeError(
                        "A geometry rectification job is already running"
                    )

            all_pages = list(project.manifest.pages)
            if page_ids is not None:
                known = set(all_pages)
                for pid in page_ids:
                    if pid not in known:
                        raise KeyError(f"Unknown page_id: {pid}")
                targets = list(page_ids)
            else:
                targets = all_pages

            job_id = uuid.uuid4().hex[:12]
            started_mono = time.monotonic()
            cancel_event = threading.Event()
            job: dict[str, Any] = {
                "job_id": job_id,
                "status": "running",
                "total": len(targets),
                "done": 0,
                "current_page_id": targets[0] if targets else None,
                "rectified_count": 0,
                "skipped_count": 0,
                "error_count": 0,
                "cancel_requested": False,
                "started_at": time.time(),
                "updated_at": time.time(),
                "elapsed_sec": 0.0,
                "result": None,
                "error": None,
            }
            self._jobs[job_id] = job
            self._started_mono[job_id] = started_mono
            self._cancel_events[job_id] = cancel_event
            self._active_job_id = job_id

            def progress_cb(info: dict[str, Any]) -> None:
                with self._lock:
                    current = self._jobs.get(job_id)
                    if current is None:
                        return
                    current["done"] = int(info.get("done", current["done"]))
                    current["total"] = int(info.get("total", current["total"]))
                    current["current_page_id"] = info.get(
                        "current_page_id", current["current_page_id"]
                    )
                    current["rectified_count"] = int(
                        info.get("rectified_count", current["rectified_count"])
                    )
                    current["skipped_count"] = int(
                        info.get("skipped_count", current["skipped_count"])
                    )
                    current["error_count"] = int(
                        info.get("error_count", current["error_count"])
                    )
                    current["updated_at"] = time.time()
                    current["elapsed_sec"] = round(
                        time.monotonic() - started_mono, 3
                    )

            def _run() -> None:
                try:
                    res = project.rectify_book_geometry(
                        page_ids=targets if page_ids is not None else None,
                        mode=mode,
                        deskew=deskew,
                        dewarp=dewarp,
                        perspective=perspective,
                        cleanup_shadows=cleanup_shadows,
                        suppress_bleedthrough=suppress_bleedthrough,
                        progress_cb=progress_cb,
                        cancel_check=cancel_event.is_set,
                    )
                    with self._lock:
                        current = self._jobs.get(job_id)
                        if current is None:
                            return
                        current["status"] = (
                            "cancelled" if res.get("cancelled") else "completed"
                        )
                        current["result"] = res
                        current["done"] = int(res.get("processed", 0))
                        current["rectified_count"] = int(
                            res.get("rectified_count", 0)
                        )
                        current["skipped_count"] = int(
                            res.get("skipped_count", 0)
                        )
                        current["error_count"] = len(res.get("errors") or [])
                        current["current_page_id"] = None
                        current["updated_at"] = time.time()
                        current["elapsed_sec"] = round(
                            time.monotonic() - started_mono, 3
                        )
                        if self._active_job_id == job_id:
                            self._active_job_id = None
                        self._trim_finished_locked()
                except Exception as exc:  # pragma: no cover - defensive boundary
                    with self._lock:
                        current = self._jobs.get(job_id)
                        if current is None:
                            return
                        current["status"] = "failed"
                        current["error"] = str(exc)
                        current["current_page_id"] = None
                        current["updated_at"] = time.time()
                        current["elapsed_sec"] = round(
                            time.monotonic() - started_mono, 3
                        )
                        if self._active_job_id == job_id:
                            self._active_job_id = None
                        self._trim_finished_locked()

            thread = threading.Thread(
                target=_run, daemon=True, name=f"geometry-job-{job_id}"
            )
            thread.start()
            return dict(job)

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        """Return a snapshot for a known job, or None."""
        with self._lock:
            if job_id not in self._jobs:
                return None
            return self._snapshot_locked(job_id)

    def get_active_job(self) -> dict[str, Any] | None:
        """Return the currently running job snapshot, if any."""
        with self._lock:
            job_id = self._active_job_id
            if job_id is None:
                return None
            job = self._jobs.get(job_id)
            if job is None or job.get("status") != "running":
                return None
            return self._snapshot_locked(job_id)

    def cancel_job(self, job_id: str) -> dict[str, Any] | None:
        """Request cancellation of a running job and return its snapshot."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if job.get("status") == "running":
                event = self._cancel_events.get(job_id)
                if event is not None:
                    event.set()
                job["cancel_requested"] = True
                job["updated_at"] = time.time()
            return self._snapshot_locked(job_id)
