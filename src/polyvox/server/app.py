"""The FastAPI app: services, routes (one module per area) and the built frontend."""

from __future__ import annotations

import asyncio
import functools
import json
import logging
from contextlib import asynccontextmanager, suppress
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from .. import engines, lora_library, models, vram
from ..config import Settings
from ..data import audio_io
from ..engines import Engine
from ..engines.voxcpm.engine import VoxCPMEngine
from ..engines.voxcpm.inference import InferenceService
from ..jobs import JobRunner
from ..prep import slicer
from ..prep.aligner import AlignService
from ..prep.asr import AsrService
from ..prep.separation import SeparationService
from ..prep.separation import load_models as separation_models
from ..prep.singing import SingingService
from ..speaker import SpeakerService
from ..training import TrainingConflict, TrainingManager
from ..updates import UpdateCheck
from . import clips, convert, datasets, events, loras, status, tts
from . import training as training_routes
from .context import Studio, free_gpu_for_training
from .guard import RequestGuard

WEB_DIST = Path(__file__).resolve().parents[3] / "web" / "dist"
# The API's schema as the web UI's types are generated from (tools/openapi.py, npm run gen:api).
OPENAPI_FILE = Path(__file__).resolve().parents[3] / "web" / "openapi.json"

logger = logging.getLogger(__name__)


def create_app(
    settings: Settings | None = None,
    service: InferenceService | None = None,  # VoxCPM's (tests give a fake one)
    training: TrainingManager | None = None,
    asr: AsrService | None = None,
    jobs: JobRunner | None = None,
    align: AlignService | None = None,
    separation: SeparationService | None = None,
    singing: SingingService | None = None,
    speaker: SpeakerService | None = None,
    engines_: dict[str, Engine] | None = None,
) -> FastAPI:
    settings = settings or Settings.from_env()
    # Where models not downloaded come from when first used: the Models tab's last choice, else
    # POLYVOX_HF_ENDPOINT.
    saved = models.saved_endpoint(settings.models_dir)
    models.use_endpoint(settings.hf_endpoint if saved is None else saved)
    audio_io.patch_torchaudio()  # voxcpm's torchaudio.load calls, without a system FFmpeg
    lora_library.migrate(settings.lora_dir)  # runs and voices from before the engine folders
    registry = engines_ or engines.create(
        settings, voxcpm=VoxCPMEngine(settings, service or InferenceService(settings))
    )
    asr = asr or AsrService(settings)
    align = align or AlignService(settings)
    slicer.vad_device = lambda: asr.device  # VAD of long recordings runs where ASR does
    # Batch sizes and model sharing for the GPU's memory (vram.py).
    gpu_gb, profile = vram.detect(asr.device)
    for device in {asr.device, *(e.device for e in registry.values())}:
        vram.apply_limit(device)
    asr.batch_seconds, align.batch_seconds = profile.asr_batch_seconds, profile.align_batch_seconds
    for engine in registry.values():
        engine.use_profile(profile)
    logger.info("GPU memory %s GB: profile '%s'", f"{gpu_gb:.1f}" if gpu_gb else "-", profile.name)
    # Compiled on CUDA unless POLYVOX_OPTIMIZE is off (as the TTS model).
    load_separation = functools.partial(
        separation_models, compile=settings.optimize is not False, batch=profile.separation_batch
    )
    separation = separation or SeparationService(lambda: asr.device, load_separation)
    singing = singing or SingingService(settings, lambda: asr.device)
    training = training or TrainingManager(
        settings,
        before_start=lambda: free_gpu_for_training(
            settings.train_gpu, *registry.values(), asr, align, separation, singing
        ),
        engines_=registry,
    )
    studio = Studio(
        settings=settings,
        registry=registry,
        asr=asr,
        align=align,
        separation=separation,
        singing=singing,
        speaker=speaker or SpeakerService(settings),
        jobs=jobs or JobRunner(),
        training=training,
        gpu_gb=gpu_gb,
        profile=profile,
        updates=UpdateCheck() if settings.update_check else None,
    )
    if studio.updates:
        studio.updates.start()  # in the background: a slow or blocked GitHub never delays anything

    async def clean_results():
        while True:
            try:
                await asyncio.to_thread(tts.prune_results, studio.jobs)
            except OSError:
                logger.warning("Unable to clean expired synthesis results", exc_info=True)
            await asyncio.sleep(60)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        cleanup = asyncio.create_task(clean_results())
        try:
            yield
        finally:
            cleanup.cancel()
            with suppress(asyncio.CancelledError):
                await cleanup
            if studio.updates:
                studio.updates.stop()
            studio.training.shutdown()  # saves a checkpoint

    app = FastAPI(title="Polyvox Studio", lifespan=lifespan)
    app.state.studio = studio
    app.add_middleware(RequestGuard, allowed_hosts=settings.allowed_hosts)

    @app.exception_handler(TrainingConflict)
    def conflict(request: Request, exc: TrainingConflict) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=409)

    @app.exception_handler(models.ModelUnavailable)
    def model_unavailable(request: Request, exc: models.ModelUnavailable) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=503)

    for area in (status, tts, loras, datasets, clips, training_routes, convert, events):
        app.include_router(area.router(studio))
    if WEB_DIST.is_dir():
        app.mount("/", StaticFiles(directory=WEB_DIST, html=True), name="web")
    return app


def openapi_json(app: FastAPI) -> str:
    """The app's OpenAPI schema as OPENAPI_FILE holds it."""
    return json.dumps(app.openapi(), indent=2, ensure_ascii=False) + "\n"
