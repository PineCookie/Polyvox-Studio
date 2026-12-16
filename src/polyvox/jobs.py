"""In-process background jobs with progress and cancellation.

For work that runs in the server process but takes too long for one request
(dataset import with transcription, later preprocessing stages). Training has
its own subprocess manager (training.py).
"""

from __future__ import annotations

import logging
import secrets
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

MAX_FINISHED = 20  # finished jobs kept for the UI to read
RATE_WINDOW_S = 5.0  # Job.rate: progress over about this long


class JobCancelled(Exception):
    """Raised inside a job when cancellation was requested."""


_current = threading.local()  # the job this thread runs (JobRunner._run)


def current() -> Job | None:
    """The job the calling thread runs, if any (code deep in a job checks its cancel request)."""
    return getattr(_current, "job", None)


def checkpoint() -> None:
    """Raise JobCancelled when the job this thread runs was asked to stop (a no-op outside jobs):
    for loops deep in a job, e.g. an engine's generation steps."""
    job = current()
    if job is not None and job.cancel_requested:
        raise JobCancelled()


class Turns:
    """One at a time, in the order asked (a lock alone is not first come, first served)."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._next = 0  # the ticket the next caller gets
        self._serving = 0  # the ticket whose turn it is
        self._gone: set[int] = set()  # tickets given up while waiting

    @contextmanager
    def turn(self, waiting: Callable[[int], None] = lambda ahead: None) -> Iterator[None]:
        """Wait for this caller's turn; `waiting(ahead)` is called now and then meanwhile with how
        many are ahead (it may raise, e.g. JobCancelled: the turn is given up)."""
        with self._cond:
            ticket = self._next
            self._next += 1
            try:
                while ticket != self._serving:
                    waiting(ticket - self._serving)
                    self._cond.wait(0.25)
            except BaseException:
                self._gone.add(ticket)
                raise
        try:
            yield
        finally:
            with self._cond:
                self._serving += 1
                while self._serving in self._gone:
                    self._gone.discard(self._serving)
                    self._serving += 1
                self._cond.notify_all()


@dataclass
class Job:
    id: str
    kind: str
    title: str
    subject: str = ""  # what it works on, e.g. a dataset id: a page opened later finds it (running_for)
    label: str = ""  # which part of the work, e.g. a dataset step
    state: str = "running"  # running | done | failed | cancelled
    phase: str = ""  # e.g. "transcribing"
    done: int = 0
    total: int = 0
    error: str | None = None
    result: dict = field(default_factory=dict)
    started: float = field(default_factory=time.time)
    finished: float | None = None
    seconds_left: float | None = None  # of the current phase, from its rate so far
    rate: float | None = None  # done per second over the last few seconds (downloads: MB/s)
    _cancel: threading.Event = field(default_factory=threading.Event, repr=False)
    _owner: str | None = field(default=None, repr=False)
    _phase_start: tuple[float, int] = (0.0, 0)  # (time, done) when the phase began
    _recent: deque = field(default_factory=deque, repr=False)  # (time, done) of this phase's last RATE_WINDOW_S

    def progress(self, phase: str, done: int, total: int) -> None:
        """Report progress; raises JobCancelled if cancellation was requested."""
        now = time.time()
        if phase != self.phase:
            self._phase_start, self.seconds_left, self.rate = (now, done), None, None
            self._recent.clear()
        else:
            since, done0 = self._phase_start
            if done > done0 and total > done:
                self.seconds_left = (now - since) / (done - done0) * (total - done)
            elif total <= done:
                self.seconds_left = 0.0
        self._recent.append((now, done))
        while len(self._recent) > 2 and now - self._recent[1][0] >= RATE_WINDOW_S:
            self._recent.popleft()
        t0, d0 = self._recent[0]
        if now - t0 >= 1.0:
            self.rate = max(0.0, (done - d0) / (now - t0))
        self.phase, self.done, self.total = phase, done, total
        if self._cancel.is_set():
            raise JobCancelled()

    @property
    def cancel_requested(self) -> bool:
        return self._cancel.is_set()

    def public(self) -> dict:
        out = {k: v for k, v in self.__dict__.items() if not k.startswith("_")}
        # A model the job needs downloading first (models.ensure_downloaded): shown with the job.
        if self.state == "running" and self.kind != "download":
            from . import models

            out["download"] = models.active_download()
        return out


class JobRunner:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, Job] = {}

    def start(
        self,
        kind: str,
        title: str,
        fn: Callable[[Job], dict],
        subject: str = "",
        label: str = "",
        *,
        owner: str | None = None,
    ) -> Job:
        """Run ``fn(job)`` in a thread; its return value becomes ``job.result``."""
        job = Job(id=uuid.uuid4().hex[:12], kind=kind, title=title, subject=subject, label=label, _owner=owner)
        with self._lock:
            self._jobs[job.id] = job
            self._prune()
        threading.Thread(target=self._run, args=(job, fn), daemon=True, name=f"job-{kind}-{job.id}").start()
        return job

    def get(self, job_id: str, owner: str = "") -> Job:
        job = self._jobs.get(job_id)
        if job is None or (job._owner is not None and not secrets.compare_digest(job._owner.encode(), owner.encode())):
            raise KeyError(f"Unknown job: {job_id}")
        return job

    def all(self) -> list[Job]:
        with self._lock:  # start / prune change the dict from other threads
            return list(self._jobs.values())

    def running(self, kind: str) -> Job | None:
        return next((j for j in self.all() if j.kind == kind and j.state == "running"), None)

    def running_for(self, subject: str) -> Job | None:
        """The running job working on ``subject``, if any."""
        return next((j for j in self.all() if j.subject == subject and j.state == "running"), None)

    def cancel(self, job_id: str, owner: str = "") -> Job:
        job = self.get(job_id, owner)
        job._cancel.set()
        return job

    def _run(self, job: Job, fn: Callable[[Job], dict]) -> None:
        _current.job = job
        try:
            job.result = fn(job) or {}
            job.state = "done"
        except JobCancelled:
            job.state = "cancelled"
        except Exception as e:
            logger.exception("Job %s (%s) failed", job.id, job.kind)
            job.state, job.error = "failed", str(e) or type(e).__name__
        finally:
            job.finished = time.time()

    def _prune(self) -> None:
        finished = sorted((j for j in self._jobs.values() if j.state != "running"), key=lambda j: j.finished or 0)
        for job in finished[: max(0, len(finished) - MAX_FINISHED)]:
            del self._jobs[job.id]
