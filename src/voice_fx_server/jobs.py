"""Fit jobs: a fit takes minutes and the whole processor, so they run one at a time in the
background (or ``parallel`` at a time, each on its share of the cores) and are polled. Kept in memory only (a restart forgets them); the latest
``KEEP`` finished ones stay readable."""

from __future__ import annotations

import logging
import queue
import threading
import time
import uuid
from collections.abc import Callable

log = logging.getLogger(__name__)
KEEP = 50


class FitJobs:
    def __init__(self, run: Callable[..., dict], parallel: int = 1):
        """``run(payload, progress=, cancelled=)`` does one fit and returns its result;
        ``parallel`` fits run at once."""
        self._run = run
        self._jobs: dict[str, dict] = {}
        self._order: list[str] = []
        self._queue: queue.Queue[str] = queue.Queue()
        self._lock = threading.Lock()
        self._workers = [threading.Thread(target=self._loop, name=f"fit-jobs-{n}", daemon=True)
                         for n in range(max(1, parallel))]
        for worker in self._workers:
            worker.start()

    def submit(self, payload) -> dict:
        job_id = uuid.uuid4().hex[:16]
        with self._lock:
            self._jobs[job_id] = {"id": job_id, "status": "queued", "created": time.time(), "progress": {},
                                  "payload": payload, "cancel": False}
            self._order.append(job_id)
            self._trim()
        self._queue.put(job_id)
        return self.get(job_id)

    def get(self, job_id: str) -> dict | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            out = {k: v for k, v in job.items() if k not in ("payload", "cancel")}
            if job["status"] == "queued":
                queued = [j for j in self._order if self._jobs[j]["status"] == "queued"]
                out["position"] = queued.index(job_id) + 1
            return out

    def cancel(self, job_id: str) -> dict | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if job["status"] == "queued":
                job.update(status="cancelled", finished=time.time(), payload=None)
            elif job["status"] == "running":
                job["cancel"] = True
        return self.get(job_id)

    def _trim(self) -> None:
        done = [j for j in self._order if self._jobs[j]["status"] in ("done", "failed", "cancelled")]
        for job_id in done[: max(0, len(done) - KEEP)]:
            self._order.remove(job_id)
            del self._jobs[job_id]

    def _loop(self) -> None:
        while True:
            job_id = self._queue.get()
            with self._lock:
                job = self._jobs.get(job_id)
                if job is None or job["status"] != "queued":
                    continue
                job.update(status="running", started=time.time())
                payload = job["payload"]

            def progress(update: dict, job=job) -> None:
                with self._lock:
                    job["progress"] = update

            try:
                result = self._run(payload, progress=progress, cancelled=lambda job=job: job["cancel"])
                update = {"status": "done", "result": result}
            except InterruptedError:
                update = {"status": "cancelled"}
            except Exception as exc:  # noqa: BLE001 - the job reports it, the loop goes on
                log.exception("fit %s failed", job_id)
                update = {"status": "failed", "error": str(exc)}
            with self._lock:
                job.update(update, finished=time.time(), payload=None)
                self._trim()
