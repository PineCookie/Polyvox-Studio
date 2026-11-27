"""Request and response bodies of the HTTP API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ..engines.base import Capabilities, Param

CleanupModel = Literal["separate", "dereverb", "denoise"]  # the clean-up options (separation.py)
Aligner = Literal["qwen3", "ctc"]


class Model(BaseModel):
    # Answers always hold every field: those with defaults count as required in their schema
    # (the web UI's generated types).
    model_config = ConfigDict(json_schema_serialization_defaults_required=True)


# ------------------------------------------------------------ status, engines, models


class GpuOut(Model):
    """The GPU's memory and the settings picked for it (vram.Profile)."""

    total_gb: float | None  # None: no CUDA GPU
    name: str  # the profile's: "16 GB or more", "12 GB", "8 GB", "under 8 GB", "CPU"
    asr_batch_seconds: float
    align_batch_seconds: float
    separation_batch: int
    exclusive: bool  # TTS and the preparation models take turns on the GPU
    swap_prep_models: bool
    denoise_on_cpu: bool
    note: str  # what doesn't fit, if anything


class UpdateOut(Model):
    version: str
    url: str


class StatusOut(Model):
    device: str  # the speech engines'
    optimize: bool
    loaded_engines: list[str]  # engines with a model in memory
    torch: str  # the PyTorch build, e.g. 2.14.1+cu130
    version: str  # this studio's
    update: UpdateOut | None  # a newer release (checked on GitHub daily)
    asr_loaded: bool
    aligner_loaded: bool
    separation_loaded: bool
    singing_loaded: bool
    cleanup: list[CleanupModel]  # clean-up options whose model is configured
    karaoke: bool  # the lead / backing vocals split's model is there
    gpu: GpuOut
    no_speech_model: bool  # no engine's model is configured or downloaded yet (a first run)


class EngineOut(Model):
    """A speech or conversion engine (engines/base.py Engine.public)."""

    id: str
    name: str
    unavailable: str | None  # why it can't run here
    training_unavailable: str | None  # why it can't train here (engines that train)
    capabilities: Capabilities
    params: list[Param]  # synthesis settings
    train_form: list[Param]  # New run's fields, with the defaults for this GPU
    model_setting: str  # its base model in the Models list
    model_id: str | None  # the Hugging Face id of the model it runs (a LoRA trained on another can't load)
    chart_losses: list[str]  # the losses a run's charts show first
    base_repo: str | None
    loaded: bool


class DownloadWayOut(Model):
    id: Literal["prebuilt", "convert", "convert_keep"]
    size_mb: int


class ModelDownloadOut(Model):
    """A model downloading because a feature needs it (sizes in MB)."""

    setting: str
    name: str
    done: float
    total: float


class EndpointOut(Model):
    endpoint: str  # the download source as kept ("" = huggingface.co)


# ------------------------------------------------------------ synthesis


class TtsProgressOut(Model):
    """The running synthesis (each engine's Progress)."""

    phase: Literal["idle", "downloading", "loading", "preparing", "compiling", "generating"]
    model: str | None = None  # downloading: the model a request needs first (step / expected in MB)
    step: float
    expected: float | None  # an estimate: the text decides when generation stops
    attempt: int  # VoxCPM retries a generation that runs far too long
    elapsed: float  # seconds
    # Loading / compiling: seconds in the phase, and how long it took last time here (None: not measured).
    phase_elapsed: float | None = None
    last_time: float | None = None


class TakesOut(Model):
    ends: list[int]  # where each take of the text ends (offsets into it)


class HeardTextOut(Model):
    text: str


class TranscriptOut(HeardTextOut):
    language: str | None


# ------------------------------------------------------------ voices


class VoiceIdOut(Model):
    id: str  # its id in the LoRA folder
    engine: str


class RvcVoiceOut(VoiceIdOut):
    index_rows: int | None  # rows of its index (training features); None: imported without one


class IndexOut(Model):
    id: str
    index_rows: int


# ------------------------------------------------------------ datasets


class DatasetIdOut(Model):
    id: str  # dataset manifest id


class DeletedOut(Model):
    deleted: str


class DeletionOut(Model):
    """What deleting a dataset removes and affects (for the confirmation)."""

    folder: str
    clips: int
    bytes: int
    runs: list[str]  # trained on its clips: can't be resumed or continued after
    outside_recordings: int  # recordings it only points at: not deleted
    blocked: Literal["shared", "job", "training"] | None  # why it can't be deleted now


class ExportFormatOut(Model):
    id: str
    label: str
    description: str
    min_seconds: float | None  # suggested clip length range
    max_seconds: float | None


class ExportDirOut(Model):
    dir: str


class DroppedOut(Model):
    dropped: int  # newly dropped


class TrimOut(Model):
    trimmed: int
    skipped: int  # can't be rewritten in place (format, or outside the dataset folder)
    review: int  # also flagged mismatch / asr_more: left for review


class ClipDroppedOut(Model):
    index: int
    dropped: bool


class CheckSummaryOut(Model):
    """Alignment checks over a whole dataset (checks.summarize)."""

    aligner: str | None
    checked: int
    flagged: int
    flags: dict[str, int]


class SourcesStatus(Model):
    clips: int
    recordings: int
    dropped: int


class ClipsLeft(Model):
    clips: int


class SliceLeft(Model):
    recordings: int  # not sliced yet
    seconds: float


class TidyLeft(Model):
    trimmable: int


# ------------------------------------------------------------ training


class StoppingOut(Model):
    stopping: str | None  # the run asked to stop


class SimilarityOut(Model):
    target: float | None  # how real clips of the training set score
    scores: dict[str, float]  # sample / reference file -> similarity to the voice


class PlanSummary(Model):
    """What a run will do (Engine.plan); the fields after ``model`` belong to one ``kind``."""

    kind: Literal["epochs", "stages", "pieces"]
    steps: int | None
    model: Literal["lora", "full", "v4_lora"]
    rank: int | None = None
    alpha: float | None = None
    # kind "epochs"
    per_step: int | None = None
    batch: int | None = None
    accum: int | None = None
    epochs: float | None = None  # the passes over the clips the steps make
    save_interval: int | None = None
    warmup_steps: int | None = None
    # kind "stages" (GPT-SoVITS)
    sovits: int | None = None
    gpt: int | None = None
    gpt_batch: int | None = None
    # kind "pieces" (RVC)
    pieces: int | None = None
    save_every: int | None = None


class PlanSamples(Model):
    every: int | None  # None: not set
    unit: Literal["steps", "epochs"]


class LoraOut(Model):
    id: str
    engine: str
    # The run / voice it belongs to: its folder's id (e.g. "gpt_sovits/speaker_a") and name.
    voice_path: str
    voice: str
    base_model: str | None
    # Hugging Face id guessed from base_model; the default when exporting.
    base_model_id: str | None
    step: int | None
    rank: int | None
    alpha: float | None
    layers: list[str] = []  # the parts its LoRA adapts (Engine.lora_layers): "lm", "dit", ...
    # Its default reference clip's transcript (GPT-SoVITS voices); None: it has none.
    reference_text: str | None = None
    version: str | None = None  # the model version, when the checkpoint records one (e.g. v2ProPlus)


class TakesIn(Model):
    engine: str
    text: str = Field(max_length=100_000)
    cloning: bool = True  # spoken with a reference or a voice


class DatasetReportOut(Model):
    id: str
    samples: int
    dropped: int
    untranscribed: int = 0  # clips without text yet: not in training
    short_clips: int = 0  # shorter than 0.3 s
    long_clips: int = 0  # longer than 30 s
    valid: int
    total_seconds: float
    min_seconds: float | None
    median_seconds: float | None
    max_seconds: float | None
    sample_rates: dict[int, int]
    errors: list[str]
    warnings: list[str]


class ImportSourceIn(Model):
    # Server-local paths: a list / CSV / JSONL file or a folder of audio + transcripts.
    source: str
    # Where to look up audio by file name when the source's paths are stale.
    audio_dir: str | None = None


class NewDatasetIn(Model):
    name: str


class DatasetIn(Model):
    id: str  # dataset manifest id


class AddSourceIn(ImportSourceIn):
    id: str  # dataset manifest id
    copy_audio: bool = True
    # Then run the steps with work left (slice, transcribe, check), with these settings
    # per step (StepIn's fields), else each step's last ones.
    run_steps: bool = False
    settings: dict[str, dict] = {}


class RunStepsIn(Model):
    id: str  # dataset manifest id
    # Per step (StepIn's fields): settings to use instead of the step's last ones.
    settings: dict[str, dict] = {}


class StepIn(Model):
    """One processing step on a dataset (prep/steps.py). Settings left out
    come from the step's last run on this dataset (its record), else defaults."""

    id: str  # dataset manifest id
    step: Literal["clean_up", "slice", "transcribe", "check", "tidy"]
    # clean_up
    models: list[Literal["separate", "dereverb", "denoise"]] | None = None
    # slice
    min_seconds: float | None = Field(None, ge=0.5, le=30)
    max_seconds: float | None = Field(None, ge=3, le=60)
    # slice (its clips' texts) and transcribe
    language: str | None = None  # "auto" (default), "" = per clip, or a code
    prompt: str | None = None
    tidy_fillers: bool | None = None
    # check
    aligner: Literal["qwen3", "ctc"] | None = None
    compare_asr: bool | None = None
    detect_singing: bool | None = None
    everything: bool = False  # check every clip again, not only those without a current check
    # tidy
    trim: bool | None = None
    normalize_lufs: float | None = Field(None, ge=-40, le=-10)


class StepStatusOut(Model):
    """Per step what still needs it (prep/steps.status), and its last settings."""

    sources: SourcesStatus
    clean_up: ClipsLeft  # not cleaned yet
    slice: SliceLeft
    transcribe: ClipsLeft  # without text
    check: ClipsLeft  # with text, not checked for it
    tidy: TidyLeft
    settings: dict[str, dict]  # per step: the settings it last ran with
    job: JobOut | None = None  # a job running on this dataset, to follow on a page opened later


class ExportIn(Model):
    id: str  # dataset manifest id
    format: str  # exporter.FORMATS id
    # A folder on the server; empty: exporter.default_dir.
    out_dir: str = ""
    min_seconds: float | None = Field(None, ge=0)
    max_seconds: float | None = Field(None, gt=0)
    sample_rate: int | None = Field(None, ge=8000, le=96000)  # None: keep each clip's rate
    language: str | None = None  # GPT-SoVITS code; None: per clip from the text


class ClipTextIn(Model):
    id: str
    index: int
    text: str


class DropFlaggedIn(Model):
    id: str
    flag: str  # a check flag, e.g. "singing"


class ClipDropIn(Model):
    id: str
    index: int
    dropped: bool = True


class ClipTrimIn(Model):
    id: str
    index: int
    # The part to keep, in seconds; both omitted: the checked edges (ClipCheck.trim_range).
    start: float | None = Field(None, ge=0)
    end: float | None = Field(None, gt=0)


class ClipCheckIn(Model):
    id: str
    index: int
    compare_asr: bool = False  # also compare with what ASR hears (otherwise as the dataset's checks did)


class ClipRangeIn(Model):
    id: str
    index: int
    start: float = Field(ge=0)
    end: float = Field(gt=0)


MAX_REFERENCE_CLIPS = 5


class ReferenceClipsIn(Model):
    """Clips of a dataset to clone the voice from (/api/tts reference_clips, as JSON)."""

    dataset: str
    indices: list[int] = Field(min_length=1, max_length=MAX_REFERENCE_CLIPS)


class ReferenceSearchIn(Model):
    """Choose reference clips among a few sets of a dataset's by what ``engine`` makes of them
    (capabilities.reference_search)."""

    dataset: str
    engine: str
    count: int | None = Field(None, ge=1, le=MAX_REFERENCE_CLIPS)  # clips per set; none: as the engine's voices


class ReferenceClipOut(Model):
    index: int
    text: str
    seconds: float


class ImportPreviewOut(Model):
    kind: str
    source: str
    rows: int
    found: int
    untranscribed: int
    missing: int
    duplicates: int
    unreadable: int
    long_recordings: int
    total_seconds: float
    median_seconds: float | None
    sample_rates: dict[int, int]
    examples: list[dict[str, str]]  # {"text", "audio"}
    missing_examples: list[str]
    suggested_name: str


class ClipRowOut(Model):
    index: int
    file: str
    text: str
    seconds: float | None
    asr: bool
    score: float | None
    flags: list[str]
    speech: tuple[float, float] | None
    peaks: list[float] | None
    dropped: bool  # dropped in review: left out of training runs
    # What trimming keeps, (start, end) seconds; None when not checked or there is little to trim.
    trim: tuple[float, float] | None


class WordOut(Model):
    text: str
    start: float
    end: float
    confidence: float
    weak: bool  # below checks.WEAK_WORD_BELOW for the aligner: likely not what was said


class HeardOut(Model):
    text: str  # what ASR heard
    extra: int  # words ASR heard that the transcript lacks
    missing: int  # transcript words ASR did not hear
    changed: int
    # (equal | missing | extra | changed, transcript part, ASR part) stretches
    diff: list[tuple[Literal["equal", "missing", "extra", "changed"], str, str]]


class ClipDetailOut(ClipRowOut):
    aligner: str | None
    words: list[WordOut]  # empty when not checked, or checked before word timings were saved
    heard: HeardOut | None  # when the check compared with ASR
    # Untranscribed sound a pause separates from the words (edge_sound): it lies
    # before / after this second. None when there is none.
    sound_before: float | None
    sound_after: float | None
    speaker: float | None = None  # similarity of the voice to the dataset's, when scored
    clipped: int | None = None  # flat tops at the peak, when measured


class ClipPageOut(Model):
    total: int
    rows: list[ClipRowOut]
    # Alignment checks over the whole dataset; None when it was never checked.
    checks: CheckSummaryOut | None
    dropped: int  # clips dropped in review, whole dataset


class JobOut(Model):
    id: str
    kind: str
    title: str
    state: Literal["running", "done", "failed", "cancelled"]
    phase: str
    done: int
    total: int
    error: str | None
    result: dict
    started: float
    finished: float | None
    seconds_left: float | None = None  # of the current phase, from its rate so far
    rate: float | None = None  # done per second over the last few seconds (downloads: MB/s)
    subject: str = ""  # e.g. the dataset it works on
    label: str = ""  # e.g. which dataset step
    download: ModelDownloadOut | None = None  # a model the job needs, downloading first


class ModelOut(Model):
    setting: str
    name: str
    purpose: str
    repo: str
    hub: Literal["huggingface", "modelscope"]
    size_mb: int
    license: str
    # downloaded: complete in the models folder; custom: configured explicitly;
    # missing: not downloaded (a Hugging Face model would then download to its cache on first use).
    state: Literal["downloaded", "custom", "missing"]
    path: str  # what the setting resolves to
    # When missing, loading still works: from the hub's cache (else the feature is unavailable).
    fallback: bool
    group: Literal["tts", "conversion", "dataset", "cleanup"]  # models.GROUPS: the Models tab's section
    # How it can be downloaded when there's a choice ([] = one way): [{"id": models.WAYS, "size_mb"}].
    ways: list[DownloadWayOut] = []


class ModelsOut(Model):
    models_dir: str
    endpoint: str  # the download source in use ("" = huggingface.co); POST /api/models/source sets it
    models: list[ModelOut]
    job: JobOut | None = None  # the download running, if any (the tab follows it again when reopened)


class SourceIn(Model):
    endpoint: str  # Hugging Face ("") or a mirror, e.g. https://hf-mirror.com


class DownloadIn(Model):
    settings: list[str] = Field(min_length=1)
    # Hugging Face or a mirror, e.g. https://hf-mirror.com (then the source from now on); None = the
    # source in use.
    endpoint: str | None = None
    # setting -> one of its ModelOut.ways (unset: "prebuilt").
    ways: dict[str, Literal["prebuilt", "convert", "convert_keep"]] = {}


class ResumeIn(Model):
    num_iters: int | None = Field(None, ge=1, le=1_000_000)


class PlanIn(Model):
    engine: str
    values: dict  # the training form's values (Engine.train_form), by name
    clips: int = Field(ge=0)  # training clips (the dataset's, less those held out)
    seconds: float = Field(0.0, ge=0)  # their audio in all
    overrides: list[str] = []  # fields set by hand: kept as they are


class PlanOut(Model):
    values: dict[str, int | float | bool | str]  # the fields that follow from the others (num_iters, ...)
    summary: PlanSummary  # what the run will do
    name_tag: str  # the model part of a run name, e.g. "voxcpm2-r32"
    samples: PlanSamples  # validation samples
