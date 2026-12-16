"""What changed, pushed to the UI (server-sent events) instead of polled: background jobs, the
running synthesis, the training run, and the status (models loaded, a newer release)."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse
from starlette.concurrency import run_in_threadpool

from .context import Studio
from .schemas import JobOut, TtsProgressOut

TICK_S = 0.25  # how often the state is compared
TRAINING_EVERY_S = 1.0  # a training run's logs grow often: at most one event a second about them
PING_S = 15.0  # a comment line keeps quiet connections open
RETRY_MS = 2000  # the browser reconnects after this long when the server goes away


class Watcher:
    """The state one connection was last sent; ``changes`` gives what differs now as (event, data).
    The first call gives everything (a new connection starts from the full state)."""

    def __init__(self, s: Studio) -> None:
        self.s = s
        self.jobs: dict[str, dict] = {}
        self.tts: dict | None = None
        self.training: dict | None | bool = False  # False: not sent yet
        self.training_at = 0.0
        self.status: tuple | None = None

    def status_signature(self) -> tuple:
        s = self.s
        return (
            tuple(e.loaded for e in s.registry.values()),
            s.asr.loaded,
            s.align.loaded,
            s.separation.loaded,
            s.singing.loaded,
            json.dumps(s.updates.info if s.updates else None),
            s.training.active_run,
        )

    def changes(self, now: float) -> list[tuple[str, object]]:
        out: list[tuple[str, object]] = []
        # A long-lived stream predates the private cookie issued for a new take.
        # Only the submitting client polls that job. Engine progress stays shared.
        jobs = {
            job.id: JobOut(**job.public()).model_dump(mode="json") for job in self.s.jobs.all() if job.kind != "tts"
        }
        out += [("job", job) for id_, job in jobs.items() if self.jobs.get(id_) != job]
        self.jobs = jobs

        tts = TtsProgressOut(**self.s.synthesis_progress()).model_dump(mode="json")
        if tts != self.tts:
            out.append(("tts", tts))
            self.tts = tts

        training = self.s.training.activity()
        if training != self.training:
            # A run starting, stopping or ending goes out at once; its logs growing, now and then.
            news = not isinstance(self.training, dict) or training is None or training["run"] != self.training["run"]
            news = news or training["stopping"] != self.training["stopping"]
            if news or now - self.training_at >= TRAINING_EVERY_S:
                out.append(("training", training))
                self.training, self.training_at = training, now

        status = self.status_signature()
        if status != self.status:
            out.append(("status", {}))  # the UI asks for the status again
            self.status = status
        return out


def event(kind: str, data: object) -> str:
    return f"event: {kind}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def stream(s: Studio, request: Request) -> AsyncIterator[str]:
    watcher = Watcher(s)
    yield f"retry: {RETRY_MS}\n\n"
    sent = time.monotonic()
    while not await request.is_disconnected():
        now = time.monotonic()
        changes = await run_in_threadpool(watcher.changes, now)  # a few stats: off the event loop
        for kind, data in changes:
            yield event(kind, data)
        if changes:
            sent = now
        elif now - sent >= PING_S:
            yield ": ping\n\n"
            sent = now
        await asyncio.sleep(TICK_S)


def router(s: Studio) -> APIRouter:
    api = APIRouter()

    @api.get("/api/events", response_class=StreamingResponse, responses={200: {"content": {"text/event-stream": {}}}})
    async def events(request: Request) -> StreamingResponse:
        """Server-sent events: ``job`` (JobOut, when a job changes), ``tts`` (TtsProgressOut),
        ``training`` ({run, stopping, logged} or null: the run training and how far its logs have
        grown; at most one a second while it only logs), ``status`` (ask GET /api/status again).
        A new connection first gets the current state of each."""
        headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
        return StreamingResponse(stream(s, request), media_type="text/event-stream", headers=headers)

    return api
