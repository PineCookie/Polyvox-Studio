// Typed client for the Polyvox Studio API (src/polyvox/server/).
// Response types come from the server's schema (api.gen.ts: `npm run gen:api` after
// `uv run python tools/openapi.py`); only narrower types the server keeps as strings are added here.
import type { components } from './api.gen'

type Schemas = components['schemas']

// A trained voice / checkpoint in the LoRA folder (its id: its path there).
export type Lora = Schemas['LoraOut']

// A TTS model family (src/polyvox/engines/base.py).
export type FormValue = number | boolean | string
export type FormValues = Record<string, FormValue>
// {another setting: the values it may have}: holds when each has one of them.
export type Condition = Record<string, FormValue[]>

// One setting an engine takes (engines/base.py Param): synthesis or a new run's.
export type EngineParam = Schemas['Param']

export type ReferenceSlot = 'reference' | 'prompt'

/** One audio input of an engine's cloning (engines/base.py ReferenceInput). */
/** One audio input of an engine's cloning (engines/base.py ReferenceInput). */
export type ReferenceInput = Schemas['ReferenceInput']

export type TagGroup = Schemas['TagGroup']

// A speech or conversion engine: capabilities, settings, whether it can run here.
export type Engine = Schemas['EngineOut']
export type Capabilities = Schemas['Capabilities']

export async function listEngines(): Promise<Engine[]> {
  return (await request('/api/engines')).json()
}

export type Status = Schemas['StatusOut']

export type EngineOptions = Record<string, number | boolean | string>

export interface SynthesisParams {
  engine: string
  text: string
  control: string // style (engines with capabilities.style)
  loraId: string | null
  // Audio for the engine's reference inputs, by slot.
  references: Partial<Record<ReferenceSlot, ReferenceAudio>>
  options: EngineOptions // the engine's params by name
  seed: number | null
}

export interface ReferenceClips {
  dataset: string
  indices: number[]
}

// An uploaded clip (with its transcript, where the input takes one), or dataset clips.
export type ReferenceAudio = { file: File; text: string } | { clips: ReferenceClips }

export type ReferenceClip = Schemas['ReferenceClipOut']

// How a dataset's reference clips are picked: the cleanest transcripts, or the clips most like its voice.
export type ReferencePick = 'text' | 'voice'

/** A dataset's best clips to clone its voice from, leaving out `exclude` (indices). */
export async function pickReferenceClips(
  dataset: string,
  count: number,
  exclude: number[],
  by: ReferencePick = 'text',
): Promise<ReferenceClip[]> {
  const q = new URLSearchParams({ id: dataset, count: String(count), by })
  for (const index of exclude) q.append('exclude', String(index))
  return (await request(`/api/dataset-references?${q}`)).json()
}

export interface SynthesisOutput {
  audio: Blob
  seed: number | null
}

async function errorMessage(resp: Response): Promise<string> {
  try {
    const body = await resp.json()
    const detail = body?.detail
    if (typeof detail === 'string') return detail
    // FastAPI validation errors: [{ loc, msg }, ...]
    if (Array.isArray(detail)) return detail.map((d) => `${d.loc?.at(-1) ?? 'input'}: ${d.msg}`).join('; ')
  } catch {
    // Non-JSON error body.
  }
  return `${resp.status} ${resp.statusText}`
}

export class ApiError extends Error {
  readonly status: number

  constructor(message: string, status: number) {
    super(message)
    this.status = status
  }
}

async function request(input: string, init?: RequestInit): Promise<Response> {
  const resp = await fetch(input, init)
  if (!resp.ok) throw new ApiError(await errorMessage(resp), resp.status)
  return resp
}

// The GPU's memory and the settings picked for it (src/polyvox/vram.py).
export type GpuProfile = Schemas['GpuOut']

export async function getStatus(): Promise<Status> {
  return (await request('/api/status')).json()
}

// Models the studio uses (src/polyvox/models.py).
export type ModelInfo = Schemas['ModelOut']

export type ModelGroup = ModelInfo['group']
export type DownloadWayId = DownloadWay['id']

export type DownloadWay = Schemas['DownloadWayOut']

export type ModelList = Omit<Schemas['ModelsOut'], 'job'> & { job: DownloadJob | null }

export type DownloadJob = Job<{ downloaded: string[] }>

export async function listModels(): Promise<ModelList> {
  return (await request('/api/models')).json()
}

/** The download source ("" = huggingface.co, or a mirror): for downloads and for models that download
 * themselves when first used; remembered by the server. Returns it as the server keeps it. */
export async function setDownloadSource(endpoint: string): Promise<string> {
  return (await (await postJson('/api/models/source', { endpoint })).json()).endpoint
}

/** Download models into the models folder: a job (phase = the setting downloading, done / total in MB).
 * ``ways``: for models with a choice, how (ModelInfo.ways). */
export async function downloadModels(
  settings: string[],
  endpoint: string,
  ways: Record<string, DownloadWayId> = {},
): Promise<DownloadJob> {
  return (await postJson('/api/models/download', { settings, endpoint, ways })).json()
}

export async function listLoras(): Promise<Lora[]> {
  return (await request('/api/loras')).json()
}

export async function exportLora(id: string, name: string, baseModel: string, half: boolean): Promise<Blob> {
  const q = new URLSearchParams({ id, name, base_model: baseModel, half: String(half) })
  return (await request(`/api/loras/export?${q}`)).blob()
}

/** Unpack a shared package into the LoRA folder: its id and engine. */
export async function importLora(file: File): Promise<{ id: string; engine: string }> {
  const form = new FormData()
  form.set('package', file)
  return (await request('/api/loras/import', { method: 'POST', body: form })).json()
}

export interface GptSovitsImport {
  name: string
  sovits: string // server-local path of the webui's SoVITS weights (.pth)
  gpt: string // and of its GPT weights (.ckpt)
  // The default reference: the best clip of a dataset, or a clip (server path) and its transcript.
  dataset?: string
  reference?: string
  reference_text?: string
}

/** A voice from files another tool made (the engine's own fields: GptSovitsImport, RvcImport). */
export async function importVoice<R extends { id: string; engine: string }>(
  engine: string,
  body: GptSovitsImport | RvcImport,
): Promise<R> {
  return (await postJson(`/api/loras/import/${encodeURIComponent(engine)}`, body)).json()
}

export interface RvcImport {
  name: string
  path: string // server-local path of the RVC WebUI's voice file (.pth)
  // Its index (training features): built from a dataset's clips, or a WebUI logs folder's total_fea.npy.
  index_dataset?: string
  index_logs?: string
}

/** A voice's index built again from a dataset or a WebUI logs folder. */
export async function rebuildRvcIndex(body: {
  id: string
  index_dataset?: string
  index_logs?: string
}): Promise<{ index_rows: number }> {
  return (await postJson('/api/convert/index', body)).json()
}

export type ConvertFile = 'cover' | 'vocals_converted' | 'instrumental' | 'vocals' | 'lead' | 'backing'
// A split's backing vocals: kept as sung, or converted on their own.
export type BackingMode = 'keep' | 'convert'

export type ConvertJob = Job<{
  files: ConvertFile[]
  seconds: number // of the recording
  took: number
  seed: number | null
  voice: string
}>

export interface ConvertParams {
  audio: File
  voice: string // an RVC voice's id
  options: EngineOptions // the engine's params (shift, index_rate, ...)
  separate: boolean // a song: vocals taken out, converted, remixed
  dereverb: boolean
  split: boolean // lead and backing vocals apart: the lead converted, the backing as `backing` says
  backing: BackingMode
  shiftInstrumental: boolean // a key change moves the instrumental too
  seed: number | null
}

/** Convert a recording in a job; its files are at convertFileUrl(job.id, name) once done. */
export async function convertRecording(p: ConvertParams): Promise<ConvertJob> {
  const form = new FormData()
  form.set('audio', p.audio)
  form.set('voice', p.voice)
  form.set('options', JSON.stringify(p.options))
  form.set('separate', String(p.separate))
  form.set('dereverb', String(p.dereverb))
  form.set('split', String(p.split))
  form.set('backing', p.backing)
  form.set('shift_instrumental', String(p.shiftInstrumental))
  if (p.seed !== null) form.set('seed', String(p.seed))
  return (await request('/api/convert', { method: 'POST', body: form })).json()
}

export function convertFileUrl(jobId: string, name: ConvertFile): string {
  return `/api/convert/${encodeURIComponent(jobId)}/${name}`
}

/** A GPT-SoVITS voice's default reference clip. */
export function voiceReferenceUrl(id: string, version: string | null = null): string {
  const q = new URLSearchParams({ id })
  if (version) q.set('v', version) // changes when the reference does (no stale cached audio)
  return `/api/loras/reference?${q}`
}

/** A new default reference: clips of a dataset (by index, as shown), or a clip and its transcript. */
export async function setVoiceReference(
  id: string,
  source: { clips: ReferenceClips } | { audio: File; text: string },
): Promise<Lora> {
  const form = new FormData()
  form.set('id', id)
  referenceSource(form, source)
  return (await request('/api/loras/reference', { method: 'POST', body: form })).json()
}

/** A saved voice (engines with capabilities.reference_voices): clips of a dataset, or one clip. */
export async function createReferenceVoice(
  engine: string,
  name: string,
  source: { clips: ReferenceClips } | { audio: File; text: string },
): Promise<{ id: string; engine: string }> {
  const form = new FormData()
  form.set('engine', engine)
  form.set('name', name)
  referenceSource(form, source)
  return (await request('/api/loras/reference-voice', { method: 'POST', body: form })).json()
}

function referenceSource(form: FormData, source: { clips: ReferenceClips } | { audio: File; text: string }) {
  if ('clips' in source) {
    form.set('dataset', source.clips.dataset)
    form.set('indices', JSON.stringify(source.clips.indices))
  } else {
    form.set('audio', source.audio)
    form.set('text', source.text)
  }
}

/** One set of clips a reference search compared (likeness of its takes to the speaker, pitch off the speaker's in semitones). */
export interface ReferenceSearchTried {
  name: string // clean | alike | typical
  indices: number[]
  likeness: number
  pitch: number | null
  score: number
}

export type ReferenceSearchJob = Job<{
  engine: string
  chosen: string
  clips: ReferenceClip[] // the kept set
  tried: ReferenceSearchTried[]
}>

/** A job: a few sets of a dataset's clips speak the same sentences with `engine`; the set most like the
 * speaker comes back as the result (nothing is saved). */
export async function searchReferences(body: {
  dataset: string
  engine: string
  count?: number
}): Promise<ReferenceSearchJob> {
  return (await postJson('/api/reference-search', body)).json()
}

export async function unloadModel(): Promise<Status> {
  return (await request('/api/model/unload', { method: 'POST' })).json()
}

export async function transcribe(audio: File, language?: string): Promise<{ text: string; language: string | null }> {
  const form = new FormData()
  form.set('audio', audio)
  if (language) form.set('language', language)
  return (await request('/api/asr', { method: 'POST', body: form })).json()
}

// The running synthesis (each engine's Progress).
export type TtsProgress = Schemas['TtsProgressOut']

/** Where each take of the text would end (offsets into it), with a reference or voice or without. */
export async function getTakes(engine: string, text: string, cloning: boolean): Promise<number[]> {
  return (await (await postJson('/api/tts/takes', { engine, text, cloning })).json()).ends
}

export async function getTtsProgress(): Promise<TtsProgress> {
  return (await request('/api/tts/progress')).json()
}

// A take spoken as a job (POST /api/tts/jobs): queued, then speaking; done = takes finished so far.
export type TtsJob = Job<{ parts: number; seed: number | null; seconds: number }>

/** Queue speech for the text: a job whose audio is at ttsFileUrl(job.id, 'take') once done, and its
 * takes at 'part_<i>' as they finish (engines that speak a long text in takes). */
export async function startSynthesis(p: SynthesisParams): Promise<TtsJob> {
  return (await request('/api/tts/jobs', { method: 'POST', body: synthesisForm(p) })).json()
}

export function ttsFileUrl(jobId: string, name: 'take' | `part_${number}`): string {
  return `/api/tts/jobs/${encodeURIComponent(jobId)}/${name}`
}

function synthesisForm(p: SynthesisParams): FormData {
  const form = new FormData()
  form.set('engine', p.engine)
  form.set('text', p.text)
  form.set('control', p.control)
  if (p.loraId) form.set('lora_id', p.loraId)
  for (const [slot, audio] of Object.entries(p.references)) {
    if ('clips' in audio) {
      form.set(`${slot}_clips`, JSON.stringify(audio.clips))
    } else {
      form.set(`${slot}_audio`, audio.file)
      if (slot === 'prompt' && audio.text.trim()) form.set('prompt_text', audio.text)
    }
  }
  form.set('options', JSON.stringify(p.options))
  if (p.seed !== null) form.set('seed', String(p.seed))
  return form
}

export interface EditOutput extends SynthesisOutput {
  span: [number, number] | null // where the new audio is, in seconds
}

/** `audio` (which says `text`) made to say `newText`: only the changed words are spoken again. */
export async function editSpeech(engine: string, audio: Blob, text: string, newText: string): Promise<EditOutput> {
  const form = new FormData()
  form.set('engine', engine)
  form.set('audio', audio, 'take.wav')
  form.set('text', text)
  form.set('new_text', newText)
  const resp = await request('/api/tts/edit', { method: 'POST', body: form })
  const seed = resp.headers.get('X-Seed')
  const start = resp.headers.get('X-Edit-Start')
  const end = resp.headers.get('X-Edit-End')
  return {
    audio: await resp.blob(),
    seed: seed === null ? null : Number(seed),
    span: start !== null && end !== null ? [Number(start), Number(end)] : null,
  }
}

// Training

export type DatasetReport = Schemas['DatasetReportOut']

export type RunStatus = RunSummary['status']

export type RunSummary = Schemas['RunSummary']

// { step, "loss/diff", "loss/stop", lr, ... } as logged by the training script.
export type MetricPoint = { step: number } & Record<string, number>

export type RunDetail = Omit<Schemas['RunDetail'], 'train' | 'val'> & {
  train: MetricPoint[]
  val: MetricPoint[]
}

const CONSOLE_LINES = 200 // as many as the server's tail

// A new run: what it trains on, the training form's TrainParams fields (scope "run") by name, and
// the engine's own settings (scope "option") in options.
export interface TrainRequest {
  name: string
  engine: string
  dataset: string
  val_dataset: string | null
  val_holdout: number
  options: FormValues
  [field: string]: FormValue | FormValues | null
}

// What a run of these settings will do (POST /api/training/plan; Engine.plan).
export type RunPlan = Schemas['PlanOut']

export async function planRun(body: {
  engine: string
  values: FormValues
  clips: number
  seconds: number
  overrides: string[]
}): Promise<RunPlan> {
  return (await postJson('/api/training/plan', body)).json()
}

function postJson(url: string, body?: unknown): Promise<Response> {
  return request(url, {
    method: 'POST',
    headers: body === undefined ? undefined : { 'Content-Type': 'application/json' },
    body: body === undefined ? undefined : JSON.stringify(body),
  })
}

const runUrl = (name: string) => `/api/training/runs/${encodeURIComponent(name)}`

export async function listDatasets(): Promise<string[]> {
  return (await request('/api/datasets')).json()
}

export type ImportPreview = Omit<Schemas['ImportPreviewOut'], 'kind'> & { kind: 'gsv' | 'csv' | 'jsonl' | 'folder' }

export async function previewImport(source: string, audioDir: string): Promise<ImportPreview> {
  return (await postJson('/api/datasets/import/preview', { source, audio_dir: audioDir || null })).json()
}

// A background job (jobs.py): `result` is the job kind's own.
export type Job<R = unknown> = Omit<Schemas['JobOut'], 'result'> & { result: R }

/** A model downloading because a feature needs it (sizes in MB). */
/** A model downloading because a feature needs it (sizes in MB). */
export type ModelDownload = Schemas['ModelDownloadOut']

// Optional clean-up before import (src/polyvox/separation.py).
export type CleanupOption = 'separate' | 'dereverb' | 'denoise'

// Forced aligners (src/polyvox/aligner.py).
export type Aligner = 'qwen3' | 'ctc'

export type CheckFlag =
  | 'singing'
  | 'other_speaker'
  | 'clipping'
  | 'mismatch'
  | 'asr_more'
  | 'filler'
  | 'edge_sound'
  | 'extra_speech'
  | 'cut_edge'
  | 'long_silence'

// Flags trimming fixes (trim-flagged).
export const TRIMMABLE_FLAGS: CheckFlag[] = ['edge_sound', 'long_silence']

// Alignment checks over a whole dataset (checks.summarize).
export type CheckSummary = Omit<Schemas['CheckSummaryOut'], 'aligner' | 'flags'> & {
  aligner: Aligner | null
  flags: Partial<Record<CheckFlag, number>>
}

// Seconds per stage of a job ("separation", "asr", ...), longest first.
export type Timings = Record<string, number>

// Processing steps of a dataset (src/polyvox/prep/steps.py), in order after its sources.
export type StepName = 'clean_up' | 'slice' | 'transcribe' | 'check' | 'tidy'
export const STEP_NAMES: StepName[] = ['clean_up', 'slice', 'transcribe', 'check', 'tidy']

export interface StepSettings {
  clean_up: { models: CleanupOption[] }
  slice: { min_seconds: number; max_seconds: number }
  // language: 'auto' = estimate from the dataset, '' = detect per clip, else a code
  transcribe: { language: string; prompt: string; tidy_fillers: boolean }
  check: { aligner: Aligner; compare_asr: boolean; detect_singing: boolean }
  tidy: { trim: boolean; normalize_lufs: number | null }
}

// Until a step has run on a dataset (steps.DEFAULTS).
export const STEP_DEFAULTS: StepSettings = {
  clean_up: { models: [] },
  slice: { min_seconds: 2, max_seconds: 15 },
  transcribe: { language: 'auto', prompt: '', tidy_fillers: true },
  check: { aligner: 'qwen3', compare_asr: false, detect_singing: false },
  tidy: { trim: true, normalize_lufs: null },
}

// What each step still has to do (dropped clips don't count), and the settings it last ran with.
export type StepStatus = Omit<Schemas['StepStatusOut'], 'settings' | 'job'> & {
  settings: { [K in StepName]?: Partial<StepSettings[K]> }
  job: Job<Record<string, unknown>> | null // running on this dataset (started from a page closed since)
}

export type StepJob = Job<Record<string, unknown> & { timings?: Timings }>

export async function getStepStatus(id: string): Promise<StepStatus> {
  return (await request(`/api/datasets/steps?id=${encodeURIComponent(id)}`)).json()
}

/** Run one step on what still needs it (`everything`: check every clip again). */
export async function runStep<S extends StepName>(
  id: string,
  step: S,
  settings: StepSettings[S],
  everything = false,
): Promise<StepJob> {
  return (await postJson('/api/datasets/step', { id, step, ...settings, everything })).json()
}

/** Run the steps with work left, in order, with these settings. */
export async function runRemaining(id: string, settings: StepSettings): Promise<StepJob> {
  return (await postJson('/api/datasets/run-remaining', { id, settings })).json()
}

// What deleting a dataset removes and affects (for the confirmation).
export type DatasetDeletion = Schemas['DeletionOut']

export async function getDeletion(id: string): Promise<DatasetDeletion> {
  return (await request(`/api/datasets/deletion?id=${encodeURIComponent(id)}`)).json()
}

/** Delete a dataset's folder for good. */
export async function deleteDataset(id: string): Promise<void> {
  await postJson('/api/datasets/delete', { id })
}

/** A new, empty dataset (sources are added on its page): its id. */
export async function newDataset(name: string): Promise<string> {
  return (await (await postJson('/api/datasets/new', { name })).json()).id
}

export type AddSourceJob = Job<{
  clips: number
  recordings: number
  steps: Record<string, Record<string, unknown>> // the remaining steps' results, with `runSteps`
  timings?: Timings
}>

/** Add a source's clips and recordings; with `runSteps`, the remaining steps run after with `settings`. */
export async function addSource(
  id: string,
  source: string,
  audioDir: string,
  copyAudio: boolean,
  runSteps: boolean,
  settings: StepSettings,
): Promise<AddSourceJob> {
  const body = { id, source, audio_dir: audioDir || null, copy_audio: copyAudio, run_steps: runSteps, settings }
  return (await postJson('/api/datasets/add-source', body)).json()
}

// Loudness normalization (src/polyvox/loudness.py).
export const DEFAULT_LUFS = -20

export type ExportFormat = Schemas['ExportFormatOut']

export const EXPORT_LANGUAGES = ['zh', 'ja', 'en', 'ko', 'yue'] as const // GPT-SoVITS codes

export interface ExportOptions {
  format: string
  out_dir: string // '' = the server's default folder
  min_seconds: number | null
  max_seconds: number | null
  sample_rate: number | null // null = keep each clip's rate
  language: string | null // GPT-SoVITS; null = per clip from the text
}

export type ExportJob = Job<{
  dir: string
  format: string
  clips: number
  seconds: number
  skipped: { short: number; long: number; unreadable: number }
}>

export async function listExportFormats(): Promise<ExportFormat[]> {
  return (await request('/api/export-formats')).json()
}

export async function exportDir(id: string, format: string): Promise<string> {
  const query = new URLSearchParams({ id, format })
  return (await (await request(`/api/datasets/export-dir?${query}`)).json()).dir
}

export async function exportDataset(id: string, options: ExportOptions): Promise<ExportJob> {
  return (await postJson('/api/datasets/export', { id, ...options })).json()
}

/** Drop every clip whose check has the flag (e.g. all sung clips); returns how many were newly dropped. */
export async function dropFlagged(id: string, flag: CheckFlag): Promise<number> {
  return (await (await postJson('/api/datasets/drop-flagged', { id, flag })).json()).dropped
}

export type TrimResult = Schemas['TrimOut']

/** Trim every clip with one flag at its checked edges (originals kept in originals/). */
export async function trimFlagged(id: string, flag: CheckFlag): Promise<TrimResult> {
  return (await postJson('/api/datasets/trim-flagged', { id, flag })).json()
}

export async function getJob<J extends Job>(id: string, signal?: AbortSignal): Promise<J> {
  return (await request(`/api/jobs/${encodeURIComponent(id)}`, { signal })).json()
}

export async function cancelJob(id: string): Promise<void> {
  await postJson(`/api/jobs/${encodeURIComponent(id)}/cancel`)
}

export type ClipRow = Omit<Schemas['ClipRowOut'], 'flags'> & { flags: CheckFlag[] }

export type AlignedWord = Schemas['WordOut']

// What ASR heard, compared with the transcript (checks.compare_asr).
export type Heard = Schemas['HeardOut']

export type ClipDetail = Omit<Schemas['ClipDetailOut'], 'flags' | 'aligner'> & {
  flags: CheckFlag[]
  aligner: Aligner | null
}

/** Trim one clip in place to `keep` seconds, or at its checked edges (the original is kept). */
export async function trimClip(id: string, index: number, keep?: [number, number]): Promise<ClipDetail> {
  const range = keep ? { start: keep[0], end: keep[1] } : {}
  return (await postJson('/api/dataset-clip/trim', { id, index, ...range })).json()
}

/** Check one clip again (alignment; `compareAsr`: also what ASR hears). */
export async function checkClip(id: string, index: number, compareAsr = false): Promise<ClipDetail> {
  return (await postJson('/api/dataset-clip/check', { id, index, compare_asr: compareAsr })).json()
}

/** What ASR hears in part of a clip. */
export async function hearClipPart(id: string, index: number, start: number, end: number): Promise<string> {
  return (await (await postJson('/api/dataset-clip/hear', { id, index, start, end })).json()).text
}

/** Change a clip's transcript; it is checked again when the dataset has checks. */
export async function setClipText(id: string, index: number, text: string): Promise<ClipDetail> {
  return (await postJson('/api/dataset-clip/text', { id, index, text })).json()
}

/** Leave a clip out of training, or bring it back. */
export async function setClipDropped(id: string, index: number, dropped: boolean): Promise<void> {
  await postJson('/api/dataset-clip/drop', { id, index, dropped })
}

export async function getDatasetClip(source: DatasetSource, index: number): Promise<ClipDetail> {
  return (await request(`/api/dataset-clip?${new URLSearchParams({ ...source, index: String(index) })}`)).json()
}

export type ClipPage = Omit<Schemas['ClipPageOut'], 'rows' | 'checks'> & {
  rows: ClipRow[]
  checks: CheckSummary | null // over the whole dataset; null: never checked
}

// A dataset in the data dir, or the copy a training run trains on.
export type DatasetSource = { id: string } | { run: string }

export async function getDatasetReport(source: DatasetSource): Promise<DatasetReport> {
  return (await request(`/api/dataset-report?${new URLSearchParams(source)}`)).json()
}

// '' = all clips, 'any' = any check flag, 'dropped', or one flag.
export type FlagFilter = '' | 'any' | 'dropped' | CheckFlag

export interface ClipFilter {
  query: string
  flag: FlagFilter
  worstFirst: boolean // lowest alignment scores first
  keep?: number[] // clip indices listed whatever the filter (just edited)
}

export async function getDatasetRows(
  source: DatasetSource,
  offset: number,
  limit: number,
  filter: ClipFilter,
): Promise<ClipPage> {
  const q = new URLSearchParams({
    ...source,
    offset: String(offset),
    limit: String(limit),
    q: filter.query,
    flag: filter.flag,
    order: filter.worstFirst ? 'worst' : 'file',
  })
  for (const index of filter.keep ?? []) q.append('keep', String(index))
  return (await request(`/api/dataset-rows?${q}`)).json()
}

// `version` changes the URL after a clip was trimmed, so the browser fetches it again.
export function datasetAudioUrl(source: DatasetSource, index: number, version = 0): string {
  return `/api/dataset-audio?${new URLSearchParams({ ...source, index: String(index), v: String(version) })}`
}

export async function listRuns(): Promise<RunSummary[]> {
  return (await request('/api/training/runs')).json()
}

/** A run; polls pass what they have (`known`) and get only what is new: metrics after
 * its last step, console lines after its log_next. Merge the answer with `appendNew`. */
export async function getRun(name: string, known?: RunDetail): Promise<RunDetail> {
  if (!known) return (await request(runUrl(name))).json()
  const since = Math.max(known.train.at(-1)?.step ?? -1, known.val.at(-1)?.step ?? -1)
  return (await request(`${runUrl(name)}?since=${since}&log_from=${known.log_next}`)).json()
}

/** A poll's answer (`run`) with its new points and console lines added to `known`'s. */
export function appendNew(known: RunDetail, run: RunDetail): RunDetail {
  // A known point at or after the first new one was logged again (a run resumed from an
  // earlier checkpoint): the new one replaces it.
  const append = (old: MetricPoint[], added: MetricPoint[]) =>
    added.length ? [...old.filter((p) => p.step < added[0].step), ...added] : old
  const train = run.since === null ? run.train : append(known.train, run.train)
  const val = run.since === null ? run.val : append(known.val, run.val)
  const kept = known.log_partial ? known.log.slice(0, -1) : known.log
  const log = run.log_appended ? [...kept, ...run.log].slice(-CONSOLE_LINES) : run.log
  return { ...run, since: null, train, val, log, log_appended: false }
}

export async function startRun(params: TrainRequest): Promise<RunDetail> {
  return (await postJson('/api/training/runs', params)).json()
}

export async function resumeRun(name: string, numIters?: number): Promise<RunDetail> {
  return (await postJson(`${runUrl(name)}/resume`, { num_iters: numIters ?? null })).json()
}

export async function stopTraining(): Promise<void> {
  await postJson('/api/training/stop')
}

export type Similarity = Schemas['SimilarityOut']

/** Speaker similarity (CAM++) of a run's samples to the voice it trains on. */
export async function getSimilarity(name: string): Promise<Similarity> {
  return (await request(`${runUrl(name)}/similarity`)).json()
}

export function sampleUrl(name: string, file: string): string {
  return `${runUrl(name)}/samples/${encodeURIComponent(file)}`
}
