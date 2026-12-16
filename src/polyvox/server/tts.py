"""Speech synthesis (answered directly, or as a job with takes as they finish), its progress, and
ASR of a reference clip."""

from __future__ import annotations

import dataclasses
import io
import json
import os
import re
import secrets
import shutil
import tempfile
import time
from pathlib import Path
from typing import Annotated

import soundfile as sf
from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse
from pydantic import ValidationError

from .. import engines, vram
from ..data import audio_io, manifests, references
from ..jobs import Job, JobRunner
from ..prep.aligner import AlignService
from ..prep.asr import load_audio
from .context import Studio, checked, found, job_cookie, same_gpu, save_upload
from .schemas import JobOut, ReferenceClipsIn, TakesIn, TakesOut, TranscriptOut, TtsProgressOut

RESULTS = Path(tempfile.gettempdir()) / "polyvox-tts"  # a folder per synthesis job; older ones pruned
KEEP_RESULTS = 30  # the UI fetches a finished take at once: these are only for a while
RESULT_TTL = 3600
PART_NAME = re.compile(r"part_\d+")


class OutOfMemory(RuntimeError):
    """Synthesis ran out of GPU memory (the message says what to do)."""


def temporary_wav() -> Path:
    fd, name = tempfile.mkstemp(prefix="polyvox_reference_", suffix=".wav")
    os.close(fd)
    return Path(name)


def prune_results(jobs: JobRunner) -> None:
    """Expire completed takes and abandoned results, leaving active jobs alone."""
    if not RESULTS.is_dir():
        return
    folders = list(RESULTS.iterdir())
    known = {j.id: j.finished for j in jobs.all() if j.kind == "tts"}
    completed = []
    for folder in folders:
        if not re.fullmatch("[0-9a-f]{12}", folder.name) or folder.is_symlink() or folder.is_junction():
            continue
        try:
            if folder.is_dir():
                finished = known.get(folder.name, folder.stat().st_mtime)
                if finished is not None:
                    completed.append((finished, folder))
        except FileNotFoundError:
            continue  # another cleanup ran concurrently
    cutoff = time.time() - RESULT_TTL
    for i, (finished, folder) in enumerate(sorted(completed, reverse=True)):
        if i >= KEEP_RESULTS or finished <= cutoff:
            shutil.rmtree(folder, ignore_errors=True)


@dataclasses.dataclass
class SynthesisForm:
    text: str
    engine: str | None
    options: str | None
    control: str
    lora_id: str | None
    prompt_text: str | None
    seed: int | None
    reference_audio: UploadFile | None
    reference_clips: str | None
    prompt_audio: UploadFile | None
    prompt_clips: str | None


def synthesis_form(
    text: Annotated[str, Form()],
    engine: Annotated[str | None, Form()] = None,  # none: engines.default()
    # The engine's settings (its params in /api/engines) as a JSON object.
    options: Annotated[str | None, Form()] = None,
    control: Annotated[str, Form()] = "",  # style / voice description
    lora_id: Annotated[str | None, Form()] = None,
    prompt_text: Annotated[str | None, Form()] = None,
    seed: Annotated[int | None, Form()] = None,
    # The engine's reference inputs (capabilities.reference_inputs) by slot, each an
    # upload or dataset clips as JSON (ReferenceClipsIn). An upload in reference_audio
    # with prompt_text and no prompt audio is the prompt too (as before the slots).
    reference_audio: Annotated[UploadFile | None, File()] = None,
    reference_clips: Annotated[str | None, Form()] = None,
    prompt_audio: Annotated[UploadFile | None, File()] = None,
    prompt_clips: Annotated[str | None, Form()] = None,
) -> SynthesisForm:
    """The form both synthesis routes take."""
    return SynthesisForm(
        text, engine, options, control, lora_id, prompt_text, seed, reference_audio, reference_clips, prompt_audio,
        prompt_clips,
    )  # fmt: skip


def router(s: Studio) -> APIRouter:
    api = APIRouter()
    phase_times = s.phase_times

    def dataset_clips(value: str) -> list[references.Clip]:
        try:
            chosen = ReferenceClipsIn.model_validate_json(value)
        except ValidationError as e:
            raise HTTPException(422, f"Invalid reference_clips: {e.errors()[0]['msg']}") from e
        manifest = found(manifests.resolve, s.settings.data_dir, chosen.dataset)
        return checked(references.clips, manifest, chosen.indices, manifests.legacy_root(s.settings.data_dir))

    def prepared(form: SynthesisForm) -> tuple[engines.Engine, engines.SynthesisRequest, list[Path]]:
        """The engine and its request for ``form``, with the uploaded / joined clips saved as files
        (the list: to remove once spoken; never the dataset's own clips)."""
        engine = form.engine or engines.default()
        tts_engine = s.registry.get(engine)
        if tts_engine is None:
            raise HTTPException(404, f"Unknown engine '{engine}'.")
        if reason := tts_engine.unavailable():
            raise HTTPException(503, f"{tts_engine.name} can't run here: {reason}")
        try:
            values = json.loads(form.options) if form.options else {}
            if not isinstance(values, dict):
                raise ValueError("options must be a JSON object.")
        except ValueError as e:
            raise HTTPException(422, f"Invalid options: {e}") from e
        given = {
            "reference": (form.reference_audio, dataset_clips(form.reference_clips) if form.reference_clips else []),
            "prompt": (form.prompt_audio, dataset_clips(form.prompt_clips) if form.prompt_clips else []),
        }
        if any(audio and clips for audio, clips in given.values()):
            raise HTTPException(422, "Give an uploaded clip or dataset clips, not both.")
        caps = tts_engine.capabilities
        if caps.reference_input("reference") is None and any(given["reference"]):
            if any(given["prompt"]):
                raise HTTPException(422, f"{tts_engine.name} takes one reference clip.")
            given["prompt"] = given.pop("reference")  # its one clip, sent the old way
            given["reference"] = (None, [])
        if any(given["prompt"]) and caps.reference_input("prompt") is None:
            raise HTTPException(422, f"{tts_engine.name} takes no prompt to continue from.")
        s.refuse_tts_during_prep()
        temporary: list[Path] = []

        def upload(file: UploadFile) -> Path:
            # As WAV when soundfile can't read it (e.g. m4a): voxcpm can't without a system FFmpeg.
            temporary.append(path := audio_io.to_wav(save_upload(file)))
            return path

        def from_clips(clips: list[references.Clip], slot: str) -> tuple[Path, str, list[Path]]:
            """(clip, its transcript, more clips) for one input: as they are where it
            takes several, its first where it takes one short clip, else one clip joined
            from them all (several clips clone a voice better than one)."""
            spec = caps.reference_input(slot)
            assert spec is not None  # slots the engine lacks were refused above
            if spec.several:
                return clips[0].audio, clips[0].text, [c.audio for c in clips[1:]]
            if spec.max_seconds or len(clips) == 1:
                return clips[0].audio, clips[0].text, []
            temporary.append(path := temporary_wav())
            return path, references.join(clips, path), []

        try:
            ref_path, extra, prompt_wav, said = None, [], None, None
            audio, clips = given["reference"]
            if clips:
                ref_path, _, extra = from_clips(clips, "reference")
            elif audio:
                ref_path = upload(audio)
                said = form.prompt_text  # no prompt audio: the reference is the prompt too (SynthesisRequest)
            audio, clips = given["prompt"]
            if clips:
                prompt_wav, said, _ = from_clips(clips, "prompt")
            elif audio:
                prompt_wav, said = upload(audio), form.prompt_text
            spec = caps.reference_input("prompt")
            if prompt_wav and spec and spec.transcript == "required" and not (said or "").strip():
                raise ValueError(f"{tts_engine.name}'s prompt needs its transcript.")
            request = engines.SynthesisRequest(
                text=form.text,
                style=form.control,
                lora_id=form.lora_id or None,
                reference_wav=ref_path,
                extra_references=extra,
                prompt_wav=prompt_wav,
                prompt_text=said,
                seed=form.seed,
                options=values,
            )
        except BaseException as e:
            for path in temporary:
                path.unlink(missing_ok=True)
            if isinstance(e, ValueError | OSError):
                raise HTTPException(422, str(e)) from e
            raise
        return tts_engine, request, temporary

    def speak(tts_engine: engines.Engine, request: engines.SynthesisRequest) -> engines.SynthesisResult:
        """Synthesize, in this caller's turn (Studio.tts_turns); running out of GPU memory raises
        OutOfMemory with what to do about it."""
        s.make_room_for_tts(tts_engine)
        try:
            with phase_times.watching(tts_engine):
                return tts_engine.synthesize(request)
        except Exception as e:
            if not vram.is_oom(e):
                raise
            vram.free_cache()
            raise OutOfMemory(
                "Out of GPU memory. Speech synthesis needs about 8 GB; free the GPU (other programs, Unload "
                "models) or try a shorter text."
            ) from e

    @api.post("/api/tts", response_class=Response, responses={200: {"content": {"audio/wav": {}}}})
    def tts(form: Annotated[SynthesisForm, Depends(synthesis_form)]) -> Response:
        """Speech for ``text``, answered when it is done (the UI uses /api/tts/jobs instead)."""
        tts_engine, request, temporary = prepared(form)
        try:
            with s.tts_turns.turn():
                result = speak(tts_engine, request)
        except KeyError as e:
            raise HTTPException(404, str(e.args[0])) from e
        except ValueError as e:
            raise HTTPException(422, str(e)) from e
        except OutOfMemory as e:
            raise HTTPException(507, str(e)) from e
        finally:
            for path in temporary:
                path.unlink(missing_ok=True)
        buf = io.BytesIO()
        sf.write(buf, result.audio, result.sample_rate, format="WAV")
        headers = {"X-Seed": str(result.seed)} if result.seed is not None else {}
        return Response(buf.getvalue(), media_type="audio/wav", headers=headers)

    @api.post("/api/tts/jobs", status_code=202)
    def tts_job(form: Annotated[SynthesisForm, Depends(synthesis_form)], http: Request, response: Response) -> JobOut:
        """Speech for ``text`` as a job: queued behind earlier ones (phase "queued", total = how many
        are ahead), then "speaking" (done / total = takes finished / expected; total 0: not known
        ahead). Engines that speak a long text in takes leave each as part_<i> as it is done; the
        whole is "take" (GET /api/tts/jobs/<job>/<name>). Result: {parts, seed, seconds}. Cancel
        stops it while queued or between generation steps."""
        tts_engine, request, temporary = prepared(form)
        cloning = bool(request.reference_wav or request.prompt_wav or request.lora_id)
        expected = len(tts_engine.takes(form.text, cloning)) if tts_engine.capabilities.takes else 0

        def run(job: Job) -> dict:
            try:
                prune_results(s.jobs)
                out = RESULTS / job.id
                out.mkdir(mode=0o700, parents=True)
                parts = 0

                def on_part(audio, rate: int) -> None:
                    nonlocal parts
                    sf.write(out / f"part_{parts}.wav", audio, rate)
                    parts += 1
                    job.progress("speaking", parts, expected)

                request.on_part = on_part
                with s.tts_turns.turn(lambda ahead: job.progress("queued", 0, ahead)):
                    job.progress("speaking", 0, expected)
                    result = speak(tts_engine, request)
                sf.write(out / "take.wav", result.audio, result.sample_rate)
                seconds = sf.info(out / "take.wav").duration
                return {"parts": parts, "seed": result.seed, "seconds": round(seconds, 2)}
            finally:
                for path in temporary:
                    path.unlink(missing_ok=True)

        owner = secrets.token_urlsafe(32)
        job = s.jobs.start("tts", "Speech synthesis", run, label=tts_engine.id, owner=owner)
        response.headers["Cache-Control"] = "private, no-store"
        response.set_cookie(
            job_cookie(job.id), owner, httponly=True, secure=http.url.scheme == "https", samesite="strict", path="/api"
        )
        # Retire cookies for jobs that have left the server's bounded history.
        live = {job_cookie(j.id) for j in s.jobs.all() if j.kind == "tts"}
        for key in http.cookies:
            if re.fullmatch(r"polyvox_take_[0-9a-f]{12}", key) and key not in live:
                response.delete_cookie(key, path="/api")
        return JobOut(**job.public())

    @api.get("/api/tts/jobs/{job_id}/{name}", response_class=FileResponse)
    def tts_job_file(job_id: str, name: str, request: Request) -> FileResponse:
        """A synthesis job's audio: "take" (the whole, once done) or "part_<i>" (a finished take)."""
        if not re.fullmatch(r"[\w-]+", job_id) or not (name == "take" or PART_NAME.fullmatch(name)):
            raise HTTPException(404, "No such file.")
        job = found(s.jobs.get, job_id, request.cookies.get(job_cookie(job_id), ""))
        if job.kind != "tts" or (job.finished is not None and time.time() - job.finished >= RESULT_TTL):
            raise HTTPException(404, "No such file.")
        path = RESULTS / job_id / f"{name}.wav"
        if not path.is_file():
            raise HTTPException(404, "No such file (kept for the last few syntheses).")
        return FileResponse(path, media_type="audio/wav", headers={"Cache-Control": "private, no-store"})

    cpu_align: list[AlignService] = []  # for edits whose engine holds the aligner's GPU

    @api.post("/api/tts/edit", response_class=Response, responses={200: {"content": {"audio/wav": {}}}})
    def edit(
        audio: Annotated[UploadFile, File()],
        text: Annotated[str, Form()],  # what the clip says
        new_text: Annotated[str, Form()],  # what it should say
        engine: Annotated[str | None, Form()] = None,  # none: the first engine that edits speech
        seed: Annotated[int | None, Form()] = None,
    ) -> Response:
        """The clip with the changed words spoken again (the rest kept as it is); headers
        X-Edit-Start / X-Edit-End: where the new audio is, in seconds."""
        if engine:
            tts_engine = s.registry.get(engine)
        else:
            tts_engine = next((e for e in s.registry.values() if e.capabilities.speech_edit), None)
        if tts_engine is None:
            raise HTTPException(404, f"Unknown engine '{engine}'." if engine else "No engine edits speech here.")
        if not tts_engine.capabilities.speech_edit:
            raise HTTPException(422, f"{tts_engine.name} can't edit speech.")
        if reason := tts_engine.unavailable():
            raise HTTPException(503, f"{tts_engine.name} can't run here: {reason}")
        s.refuse_tts_during_prep()
        s.make_room_for_tts(tts_engine)

        def align(path: Path, said: str) -> list[tuple[float, float]]:
            # The aligner beside the engine on its GPU would squeeze out the engine: then on the CPU.
            if same_gpu(s.align.device, tts_engine.device) or not s.gpu_free():
                if not cpu_align:
                    cpu_align.append(AlignService(dataclasses.replace(s.settings, asr_device="cpu")))
                (aligned,) = cpu_align[0].align([load_audio(path)], [said])
            else:
                (aligned,) = s.aligned([load_audio(path)], [said], "qwen3")
            return [(w.start, w.end) for w in aligned.words]

        path = audio_io.to_wav(save_upload(audio))
        try:
            with s.tts_turns.turn(), phase_times.watching(tts_engine):
                result = tts_engine.edit(engines.EditRequest(path, text, new_text, align, seed))
        except ValueError as e:
            raise HTTPException(422, str(e)) from e
        except Exception as e:
            if not vram.is_oom(e):
                raise
            vram.free_cache()
            raise HTTPException(507, "Out of GPU memory: free the GPU (other programs, Unload models).") from e
        finally:
            path.unlink(missing_ok=True)
        buf = io.BytesIO()
        sf.write(buf, result.audio, result.sample_rate, format="WAV")
        headers = {"X-Seed": str(result.seed)} if result.seed is not None else {}
        if result.span:
            headers |= {"X-Edit-Start": f"{result.span[0]:.3f}", "X-Edit-End": f"{result.span[1]:.3f}"}
        return Response(buf.getvalue(), media_type="audio/wav", headers=headers)

    @api.post("/api/tts/takes")
    def takes(body: TakesIn) -> TakesOut:
        """Where each take of the text would end (offsets into it; engines whose capabilities say
        ``takes``, others: none), for the editor to show."""
        engine = s.registry.get(body.engine)
        if engine is None:
            raise HTTPException(404, f"Unknown engine '{body.engine}'.")
        return TakesOut(ends=engine.takes(body.text, body.cloning))

    @api.get("/api/tts/progress")
    def tts_progress() -> TtsProgressOut:
        """The running synthesis (Studio.synthesis_progress); /api/events pushes the same."""
        return TtsProgressOut(**s.synthesis_progress())

    @api.post("/api/asr")
    def transcribe(
        audio: Annotated[UploadFile, File()],
        language: Annotated[str | None, Form()] = None,
        prompt: Annotated[str | None, Form()] = None,
    ) -> TranscriptOut:
        if not s.gpu_free():
            raise HTTPException(
                409, f"Run '{s.training.active_run}' is training on the GPU that ASR uses. Wait for it to finish."
            )
        s.make_room_for_prep()
        path = save_upload(audio)
        try:
            (result,) = s.asr.transcribe([load_audio(path)], language=language or None, prompt=prompt or None)
        except (ValueError, RuntimeError) as e:
            raise HTTPException(422, str(e)) from e
        finally:
            path.unlink(missing_ok=True)
        return TranscriptOut(text=result.text, language=result.language)

    return api
