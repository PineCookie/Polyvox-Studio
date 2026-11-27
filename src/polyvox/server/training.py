"""Training runs: start, resume, stop, details, samples and their speaker similarity."""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from ..training import RunDetail, RunSummary, TrainParams
from .context import Studio, checked, found
from .schemas import PlanIn, PlanOut, ResumeIn, SimilarityOut, StoppingOut

logger = logging.getLogger(__name__)


def router(s: Studio) -> APIRouter:
    api = APIRouter()
    training = s.training

    @api.get("/api/training/runs")
    def list_runs() -> list[RunSummary]:
        return training.list_runs()

    @api.post("/api/training/runs")
    def start_run(params: TrainParams) -> RunDetail:
        return checked(training.start, params)

    @api.post("/api/training/plan")
    def plan_run(body: PlanIn) -> PlanOut:
        """A new run's size from the form's values and its training clips (Engine.plan): the
        steps etc. that follow (not the ``overrides``), a summary, the model part of its name."""
        engine = s.registry.get(body.engine)
        if engine is None or not engine.capabilities.training:
            raise HTTPException(404, f"No engine '{body.engine}' trains here.")
        return PlanOut(**checked(engine.plan, body.values, body.clips, body.seconds, body.overrides))

    @api.get("/api/training/runs/{name}")
    def run_detail(name: str, since: int | None = None, log_from: int | None = None) -> RunDetail:
        """Polls while training: ``since``, only the metric points after that step;
        ``log_from`` (the last answer's log_next), only the console lines from there."""
        return found(training.detail, name, since, log_from)

    @api.post("/api/training/runs/{name}/resume")
    def resume_run(name: str, body: ResumeIn | None = None) -> RunDetail:
        return checked(training.resume, name, body.num_iters if body else None)

    @api.post("/api/training/stop")
    def stop_training() -> StoppingOut:
        training.stop()
        return StoppingOut(stopping=training.active_run)

    @api.get("/api/training/runs/{name}/similarity")
    def run_similarity(name: str) -> SimilarityOut:
        """Speaker similarity of the run's samples to its training voice (speaker.py)."""
        run_dir = found(training.run_dir, name)
        manifest = found(training.train_manifest, name)
        try:
            return SimilarityOut(**s.speaker.score_run(run_dir, manifest))
        except (OSError, ValueError, RuntimeError) as e:
            logger.warning("Similarity of %s failed: %s", name, e)
            raise HTTPException(503, f"Speaker similarity unavailable: {e}") from e

    @api.get("/api/training/runs/{name}/samples/{file}", response_class=FileResponse)
    def run_sample(name: str, file: str) -> FileResponse:
        return FileResponse(found(training.sample_file, name, file), media_type="audio/wav")

    return api
