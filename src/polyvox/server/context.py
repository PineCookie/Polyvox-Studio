"""What the routes share: the services and the rules for who may use the GPU."""

from __future__ import annotations

import dataclasses
import functools
import importlib.metadata
import logging
import os
import shutil
import tempfile
from pathlib import Path

from fastapi import HTTPException, UploadFile

from .. import models, timing, vram
from ..config import Settings
from ..data import manifests
from ..engines import Engine
from ..jobs import JobRunner, Turns
from ..prep import checks
from ..prep import separation as separation_mod
from ..prep.aligner import AlignService
from ..prep.asr import AsrService, load_audio
from ..prep.separation import SeparationService
from ..prep.singing import SingingService
from ..speaker import SpeakerService
from ..training import TrainingManager
from ..updates import UpdateCheck, current_version
from .phase_times import ONE_OFF, PhaseTimes

logger = logging.getLogger(__name__)


def job_cookie(job_id: str) -> str:
    """One private cookie per take, including when several requests start concurrently."""
    return f"polyvox_take_{job_id}"


# Job kinds (JobRunner.start) of dataset work, which loads ASR / aligner / separation models.
PREP_JOBS = ("import", "step", "normalize")
# Job kinds that keep a speech or conversion engine on the GPU.
ENGINE_JOBS = ("convert", "reference_search", "tts")


def cuda_index(device: str) -> int | None:
    if not device.startswith("cuda"):
        return None
    index = device.partition(":")[2]
    return int(index) if index else 0


def same_gpu(a: str, b: str) -> bool:
    return a.startswith("cuda") and b.startswith("cuda") and cuda_index(a) == cuda_index(b)


def free_gpu_for_training(
    train_gpu: int | None, *helpers: Engine | AsrService | AlignService | SeparationService | SingingService
) -> None:
    """Unload the models (engines, preparation models) that sit on the GPU a training job will use."""
    for helper in helpers:
        if helper.loaded and cuda_index(helper.device) == (train_gpu or 0):
            helper.unload()


@dataclasses.dataclass
class Studio:
    settings: Settings
    registry: dict[str, Engine]
    asr: AsrService
    align: AlignService
    separation: SeparationService
    singing: SingingService
    speaker: SpeakerService
    jobs: JobRunner
    training: TrainingManager
    gpu_gb: float | None
    profile: vram.Profile
    updates: UpdateCheck | None = None  # None: not checked (POLYVOX_UPDATE_CHECK=0, tests)
    # Syntheses and edits take turns, in the order asked (a queue of takes).
    tts_turns: Turns = dataclasses.field(default_factory=Turns)

    @functools.cached_property
    def phase_times(self) -> PhaseTimes:
        """How long loading / compiling took the last time, per engine (progress hints)."""
        return PhaseTimes(self.settings.models_dir / ".phase-times.json")

    def synthesis_progress(self) -> dict:
        """The running synthesis (TtsProgressOut): phase (idle | downloading | loading | preparing |
        compiling | generating), step and expected steps (an estimate: the text decides when it
        stops), attempt (VoxCPM retries a run-away generation) and elapsed seconds. While a model it
        needs downloads first: phase downloading, model (its name), step / expected in MB. In
        loading / compiling: phase_elapsed (seconds in it) and last_time (how long it took the last
        time on this computer; None: not measured yet)."""
        if (fetching := models.active_download()) is not None:
            return {"phase": "downloading", "model": fetching["name"], "step": fetching["done"],
                    "expected": fetching["total"], "attempt": 1, "elapsed": 0.0}  # fmt: skip
        progresses = [(e.id, e.progress()) for e in self.registry.values()]
        engine_id, progress = next((p for p in progresses if p[1]["phase"] != "idle"), progresses[0])
        if progress["phase"] == "idle":  # what an idle engine last did isn't news
            return {"phase": "idle", "step": 0, "expected": None, "attempt": 0, "elapsed": 0.0}
        if progress["phase"] in ONE_OFF:
            now = self.phase_times.current(engine_id)
            progress = {
                **progress,
                "phase_elapsed": round(now[1], 1) if now and now[0] == progress["phase"] else None,
                "last_time": self.phase_times.last(engine_id, progress["phase"]),
            }
        return progress

    def cleanup_models(self) -> dict[str, str]:
        """Import clean-up option -> its RoFormer checkpoint ("" = not available). Looked up
        each time: a model downloaded meanwhile is used."""
        return {
            "separate": self.settings.model_path("vocals_model"),
            "dereverb": self.settings.model_path("dereverb_model"),
            "denoise": self.settings.model_path("denoise_model"),
        }

    def status(self) -> dict:
        settings = self.settings
        devices = sorted({e.device for e in self.registry.values()})
        return {
            "device": ", ".join(devices),  # the speech engines'
            "optimize": settings.optimize
            if settings.optimize is not None
            else any(d.startswith("cuda") for d in devices),
            # Engines with a model in memory (one per GPU at a time).
            "loaded_engines": [e.id for e in self.registry.values() if e.loaded],
            # The PyTorch build (e.g. 2.14.1+cu130): which of run.bat / run.sh's variants runs.
            "torch": importlib.metadata.version("torch"),
            "version": current_version(),
            # A newer release ({"version", "url"}), else None.
            "update": self.updates.info if self.updates else None,
            "asr_loaded": self.asr.loaded,
            "aligner_loaded": self.align.loaded,
            "separation_loaded": self.separation.loaded,
            "singing_loaded": self.singing.loaded,
            # Import clean-up options whose model is configured.
            "cleanup": [k for k, v in self.cleanup_models().items() if v],
            # Covers can split lead and backing vocals (its model is there).
            "karaoke": bool(settings.model_path("karaoke_model")),
            # The GPU's memory and the settings picked for it (vram.Profile).
            "gpu": {"total_gb": round(self.gpu_gb, 1) if self.gpu_gb else None, **self.profile.public()},
            # No engine's model is configured or in the models folder (a first run: the UI points to
            # the Models tab; loading one would download it to the Hugging Face cache).
            "no_speech_model": not models.any_available(settings, [e.model_setting for e in self.registry.values()]),
        }

    def unload_all(self) -> None:
        # Frees all GPU memory the server holds: TTS engines, ASR and the aligner.
        for engine in self.registry.values():
            engine.unload()
        self.asr.unload()
        self.align.unload()
        self.separation.unload()
        self.singing.unload()

    # ------------------------------------------------------------ GPU rules
    def make_room_for_prep(self) -> None:
        """On a card that fits one model group (vram.Profile.exclusive), unload TTS
        before ASR / alignment / separation work on its GPU."""
        if self.profile.exclusive:
            for engine in self.registry.values():
                if engine.loaded and same_gpu(engine.device, self.asr.device):
                    engine.unload()

    def make_room_for_tts(self, engine: Engine) -> None:
        # One TTS engine per GPU: each takes 5-8 GB.
        for other in self.registry.values():
            if other is not engine and other.loaded and same_gpu(other.device, engine.device):
                other.unload()
        if self.profile.exclusive:
            for helper in (self.asr, self.align, self.separation, self.singing):
                if helper.loaded and same_gpu(helper.device, engine.device):
                    helper.unload()

    def take_gpu(self, owner) -> None:
        """On cards that fit one preparation model at a time (Profile.swap_prep_models),
        park the others in CPU memory before ``owner`` runs."""
        if self.profile.swap_prep_models:
            for helper in (self.asr, self.align, self.separation, self.singing):
                if helper is not owner:
                    helper.park()

    def gpu_free(self) -> bool:
        """ASR and alignment can run: no training on their GPU."""
        return not (self.training.active_run and cuda_index(self.asr.device) == (self.settings.train_gpu or 0))

    def running_job(self, kinds: tuple[str, ...]):
        return next((j for k in kinds if (j := self.jobs.running(k))), None)

    def refuse_tts_during_prep(self) -> None:
        """On a card that fits one model group at a time, speech waits for dataset work."""
        if self.profile.exclusive and (running := self.running_job(PREP_JOBS)):
            raise HTTPException(409, f"This GPU fits one model group at a time: wait for “{running.title}”.")

    def refuse_if_busy(self, gpu: bool) -> None:
        """One preparation job at a time; GPU stages wait for training on their GPU and, on a card
        that fits one model group at a time, for jobs that keep a speech engine on it."""
        if running := self.running_job(PREP_JOBS):
            raise HTTPException(409, f"Wait for “{running.title}” to finish.")
        if gpu and self.profile.exclusive and (running := self.running_job(ENGINE_JOBS)):
            raise HTTPException(409, f"This GPU fits one model group at a time: wait for “{running.title}”.")
        if gpu and not self.gpu_free():
            raise HTTPException(
                409,
                f"Run '{self.training.active_run}' is training on the GPU that ASR and alignment use. Wait for it, "
                "or set POLYVOX_ASR_DEVICE to another GPU.",
            )
        if gpu:
            self.make_room_for_prep()

    # ------------------------------------------------------------ prep models, taking turns
    def aligned(self, wavs: list, texts: list[str], kind: str) -> list:
        self.take_gpu(self.align)
        return self.align.align(wavs, texts, kind)

    def sung(self, wavs: list) -> list:
        self.take_gpu(self.singing)
        return self.singing.scores(wavs)

    def voices(self, wavs: list):
        """Speaker embeddings for the dataset check, on the prep GPU (CAM++ is small)."""
        return self.speaker.embed_wavs(wavs, self.asr.device)

    def separated(self, chain: separation_mod.Chain) -> separation_mod.Chain:
        def process(audio):
            self.take_gpu(self.separation)
            return chain.process(audio)

        return dataclasses.replace(chain, process=process)

    def checker(self, kind: str, compare_asr: bool = False, detect_singing: bool = False) -> checks.Checker:
        def heard_texts(wavs: list) -> list[str]:
            self.take_gpu(self.asr)
            return [r.text for r in self.asr.transcribe(wavs)]

        return checks.make_checker(
            lambda wavs, texts: self.aligned(wavs, texts, kind),
            kind,
            transcribe=heard_texts if compare_asr else None,
            singing=self.sung if detect_singing else None,
        )

    def check_clip_again(self, manifest: Path, index: int, compare_asr: bool | None = None) -> None:
        """Check one clip with the dataset's aligner (Qwen3 when never checked).
        ``compare_asr`` None: compare with ASR if the dataset's checks did; True
        also compares a text ASR made. Flags sung clips if the checks did."""
        saved = manifests.read_sidecar(manifest.parent / manifests.ALIGN_FILE)
        kind = saved.get("aligner") if saved.get("aligner") in ("qwen3", "ctc") else "qwen3"
        clips = saved.get("clips", {}).values()
        compared = any(c.get("asr") for c in clips) if compare_asr is None else compare_asr
        sang = any(c.get("singing") for c in clips)
        self.make_room_for_prep()
        root = manifests.legacy_root(self.settings.data_dir)
        checker_ = self.checker(kind, compared, sang)
        compare = True if compare_asr else None
        checks.check_one(manifest, root, index, checker_, kind, load_audio, compare, self.voices)


def has_checks(manifest: Path) -> bool:
    return manifests.read_sidecar(manifest.parent / manifests.ALIGN_FILE).get("aligner") in ("qwen3", "ctc")


def logged_timings(what: str, times: timing.Timings) -> dict[str, float]:
    """Seconds per stage (timing.Timings.summary), also logged."""
    summary = times.summary()
    logger.info("%s took %s", what, ", ".join(f"{k} {v:.1f} s" for k, v in summary.items()))
    return summary


def found(fn, *args):
    try:
        return fn(*args)
    except KeyError as e:
        raise HTTPException(404, str(e.args[0])) from e


def checked(fn, *args):
    try:
        return found(fn, *args)
    except (ValueError, OSError) as e:
        raise HTTPException(422, str(e)) from e


def save_upload(upload: UploadFile) -> Path:
    suffix = Path(upload.filename or "").suffix or ".wav"
    fd, name = tempfile.mkstemp(prefix="polyvox_upload_", suffix=suffix)
    with os.fdopen(fd, "wb") as out:
        shutil.copyfileobj(upload.file, out)
    return Path(name)
